"""Vendor-neutral collective communication cost model (α-β envelope + group-limited MoE RouteFanout).

Law 9 (docs/architecture-principles.md):
- Never branches on vendor names or CUDA-only terms; uses HardwareSpec fabric primitives:
  `scale_up_domain_size`, `scale_up_bw_gbps`, `in_network_reduction`, `scale_out_bw_gbps`,
  `intra_hop_latency_us`, `inter_hop_latency_us`.
"""

from __future__ import annotations

import math

from .hardware import HardwareSpec
from .ir import CommSpec, WorkloadPoint, dtype_bytes


def _hypergeom_distinct_destinations(
    num_dests: int,
    experts_per_dest: int,
    total_experts: int,
    top_k: int,
) -> float:
    """Expected number of distinct destinations reached when choosing `top_k` of `total_experts`."""
    if num_dests <= 1 or top_k <= 0 or total_experts <= 0 or experts_per_dest <= 0:
        return 0.0
    top_k = min(top_k, total_experts)
    if total_experts - experts_per_dest < top_k:
        p_miss = 0.0
    else:
        p_miss = math.comb(total_experts - experts_per_dest, top_k) / math.comb(total_experts, top_k)
    return float(num_dests) * (1.0 - p_miss)


def _moe_all_to_all_cost(
    spec: CommSpec,
    payload_bytes: float,
    hw: HardwareSpec,
) -> tuple[float, float, str]:
    """Two-level byte-conserving MoE AllToAll with DeepEP dedup & group-limited routing."""
    n = spec.group_size
    if n <= 1 or payload_bytes <= 0.0:
        return 0.0, 0.0, "ep=1 -> 0"

    dom = max(1, hw.scale_up_domain_size)
    e_tot = max(n, spec.moe_num_experts)
    k = max(1, spec.moe_top_k)

    # Total wire factor (fraction of payload leaving the local rank)
    if spec.dedup_dispatch and spec.moe_num_experts > 0:
        # Respect group-limited routing (e.g., DeepSeek-V3 n_group=8, topk_group=4):
        # routing restricts picks to `topk_group / n_group` of expert groups!
        n_grp = max(1, spec.moe_n_group)
        tk_grp = max(1, min(n_grp, spec.moe_topk_group))
        eff_dests = max(1, round(n * (tk_grp / n_grp))) if n_grp > 1 and n >= n_grp else n
        eff_experts = max(eff_dests, round(e_tot * (tk_grp / n_grp))) if n_grp > 1 and n >= n_grp else e_tot
        e_per_rank = max(1, eff_experts // eff_dests)
        distinct_ranks = _hypergeom_distinct_destinations(eff_dests, e_per_rank, eff_experts, k)
        # Dedup ratio vs naive k copies; subtract local rank's (1/n) self-traffic
        total_factor = ((n - 1.0) / n) * min(1.0, distinct_ranks / float(k))
    else:
        total_factor = (n - 1.0) / n

    total_wire = payload_bytes * total_factor

    # Single-node (all within scale-up domain)
    if n <= dom:
        hops = max(1, math.ceil(math.log2(n)))
        t_s = total_wire / hw.scale_up_bw_bytes_s + hops * hw.intra_hop_latency_us * 1e-6
        return (
            total_wire,
            t_s,
            (f"all_to_all intra(N={n}, dedup={spec.dedup_dispatch}): "
            f"{total_wire/1e6:.2f}MB / {hw.scale_up_bw_gbps:.0f}GB/s + {hops}*{hw.intra_hop_latency_us:.1f}us"),
        )

    # Multi-node 2-level byte-conserving split: distinct remote nodes over scale-out,
    # remainder over scale-up (DeepEP internode hierarchical dispatch/combine).
    n_nodes = max(2, math.ceil(n / dom))
    if spec.dedup_dispatch and spec.moe_num_experts > 0:
        n_grp = max(1, spec.moe_n_group)
        tk_grp = max(1, min(n_grp, spec.moe_topk_group))
        eff_nodes = max(1, min(n_nodes, round(n_nodes * (tk_grp / n_grp)))) if n_grp > 1 else n_nodes
        eff_experts = max(eff_nodes, round(e_tot * (tk_grp / n_grp))) if n_grp > 1 else e_tot
        e_per_node = max(1, eff_experts // eff_nodes)
        distinct_nodes = _hypergeom_distinct_destinations(eff_nodes, e_per_node, eff_experts, k)
        inter_factor = ((n_nodes - 1.0) / n_nodes) * min(1.0, distinct_nodes / float(k))
    else:
        inter_factor = ((n_nodes - 1.0) / n_nodes) * total_factor

    inter_wire = min(total_wire, payload_bytes * inter_factor)
    intra_wire = max(0.0, total_wire - inter_wire)

    inter_hops = max(1, math.ceil(math.log2(n_nodes)))
    intra_hops = max(1, math.ceil(math.log2(dom)))
    t_inter = inter_wire / hw.scale_out_bw_bytes_s + inter_hops * hw.inter_hop_latency_us * 1e-6
    t_intra = intra_wire / hw.scale_up_bw_bytes_s + intra_hops * hw.intra_hop_latency_us * 1e-6
    t_s = t_inter + t_intra
    return (
        total_wire,
        t_s,
        (f"all_to_all hier(N={n}, nodes={n_nodes}, grp={spec.moe_topk_group}/{spec.moe_n_group}): "
        f"inter={inter_wire/1e6:.2f}MB/{hw.scale_out_bw_gbps:.0f}GB/s + "
        f"intra={intra_wire/1e6:.2f}MB/{hw.scale_up_bw_gbps:.0f}GB/s"),
    )


class AlphaBetaCommPricer:
    """Hardware-feasible α-β collective algorithm envelope + hierarchical multi-node costing."""

    def price_comm(
        self,
        spec: CommSpec,
        point: WorkloadPoint,
        hw: HardwareSpec,
    ) -> tuple[float, float, str]:
        n = max(1, spec.group_size)
        if n <= 1:
            return 0.0, 0.0, "group=1 -> 0"

        elems = 1.0
        for ax in spec.payload_axes:
            elems *= ax.eval_size(point, batch_scale_den=spec.batch_scale_den)
        payload = elems * dtype_bytes(spec.dtype)
        if payload <= 0.0:
            return 0.0, 0.0, "payload=0"

        if spec.comm_op == "all_to_all":
            return _moe_all_to_all_cost(spec, payload, hw)

        dom = max(1, hw.scale_up_domain_size)
        intra_bw = hw.scale_up_bw_bytes_s
        inter_bw = hw.scale_out_bw_bytes_s
        intra_lat = hw.intra_hop_latency_us * 1e-6
        inter_lat = hw.inter_hop_latency_us * 1e-6

        if spec.comm_op == "p2p":
            # Pipeline stage boundary: cross-node when total stage GPUs >= scale_up_domain
            use_intra = n <= dom and spec.group_axis != "pp"
            bw = intra_bw if use_intra else inter_bw
            lat = intra_lat if use_intra else inter_lat
            t_s = payload / bw + lat
            return (
                payload,
                t_s,
                f"p2p: {payload/1e6:.2f}MB / {bw/1e9:.0f}GB/s + {lat*1e6:.1f}us",
            )

        if spec.comm_op == "all_reduce":
            if n <= dom:
                # Hardware-feasible intra-node algorithm envelope: pick fastest at this payload!
                candidates: list[tuple[str, float, float]] = []
                # 1. One-shot (direct all-to-all): 1 hop, (N-1)*T — wins for tiny decode payloads
                w_1 = (n - 1.0) * payload
                candidates.append(("one_shot", w_1, w_1 / intra_bw + 1.0 * intra_lat))
                # 2. Two-shot: 2 hops, 2*(N-1)/N * T
                w_2 = 2.0 * (n - 1.0) / n * payload
                candidates.append(("two_shot", w_2, w_2 / intra_bw + 2.0 * intra_lat))
                # 3. In-network reduction (NVLS / SHARP): 2 hops, (N-1)/N * T
                if hw.in_network_reduction:
                    w_nv = (n - 1.0) / n * payload
                    candidates.append(("in_net_red", w_nv, w_nv / intra_bw + 2.0 * intra_lat))
                # 4. Ring/Tree fallback
                hops = 2.0 * math.ceil(math.log2(n))
                candidates.append(("ring", w_2, w_2 / intra_bw + hops * intra_lat))
                best_name, best_w, best_t = min(candidates, key=lambda c: c[2])
                return (
                    best_w,
                    best_t,
                    f"all_reduce[{best_name}](N={n}): {best_w/1e6:.2f}MB / {hw.scale_up_bw_gbps:.0f}GB/s",
                )
            # Hierarchical 3-phase cross-node AllReduce: intra RS -> inter AR -> intra AG
            if n % dom == 0 and dom > 1:
                n_nodes = n // dom
                w_rs = (dom - 1.0) / dom * payload
                w_ar_inter = 2.0 * (n_nodes - 1.0) / n_nodes * (payload / dom)
                w_ag = w_rs
                t_rs = w_rs / intra_bw + math.ceil(math.log2(dom)) * intra_lat
                t_ar = w_ar_inter / inter_bw + 2.0 * math.ceil(math.log2(n_nodes)) * inter_lat
                t_ag = w_ag / intra_bw + math.ceil(math.log2(dom)) * intra_lat
                total_w = w_rs + w_ar_inter + w_ag
                return (
                    total_w,
                    t_rs + t_ar + t_ag,
                    (f"all_reduce[hier](N={n}, {n_nodes}x{dom}): "
                    f"intra={(w_rs+w_ag)/1e6:.2f}MB + inter={w_ar_inter/1e6:.2f}MB"),
                )
            # Non-divisible multi-node fallback: inter-node ring
            w_ring = 2.0 * (n - 1.0) / n * payload
            hops = 2.0 * math.ceil(math.log2(n))
            t_s = w_ring / inter_bw + hops * inter_lat
            return (
                w_ring,
                t_s,
                f"all_reduce[inter_ring](N={n}): {w_ring/1e6:.2f}MB / {hw.scale_out_bw_gbps:.0f}GB/s",
            )

        # all_gather / reduce_scatter
        w = (n - 1.0) / n * payload
        hops = max(1, math.ceil(math.log2(n)))
        use_intra = n <= dom
        bw = intra_bw if use_intra else inter_bw
        lat = intra_lat if use_intra else inter_lat
        t_s = w / bw + hops * lat
        return (
            w,
            t_s,
            f"{spec.comm_op}(N={n}): {w/1e6:.2f}MB / {bw/1e9:.0f}GB/s + {hops}*{lat*1e6:.1f}us",
        )
