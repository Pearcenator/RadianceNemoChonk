/* rad_gdp_anchor.h -- the layout of a gated-DeltaProduct state slot under the `anchor` state form.
 *
 * docs/OPS.md, `state_form`, as kda_update and ssd_update serve it: a speculating sequence keeps
 * one committed state (the anchor, state_idx column 0) and, in a second slot of the same shape
 * (column width / 2), one replay record per row of the last verify window. The next verify replays
 * the first `num_accepted` records onto the anchor, publishes it, and runs its own rows from there.
 * A prefill (gdp_update's prefill mode, gdp_chunk) commits column 0 and clears the count, so a
 * decode step after it replays nothing.
 *
 * A record holds exactly what the token's update consumed, so a replay is the same arithmetic as
 * the step that ran it, and a state reached through any accept/reject chain is the state a plain
 * token-at-a-time decode would hold, to the bit, on the implementation that wrote the records:
 *
 *     alpha = exp(g)              the token's decay factor (f32, as applied)
 *     beta_j = sigmoid(b_j)       j < householder
 *     k^_j                        the L2-normalised key of step j (f32, as applied)
 *     v_j                         the raw value row of step j (bf16 widened to f32)
 *
 * libr4d splits head_v into 32-row groups, a workgroup each, and the workgroups of one head run
 * concurrently: each group replays from its own copy of alpha, the betas and the keys and keeps
 * its own count, so no group reads what another is overwriting. Everything below is in f32
 * elements inside one head's [head_v, head_k] block of the scratch slot:
 *
 *     [0, groups)                        the count of records, one copy a group (rows the last
 *                                        verify wrote; 0 after a prefill)
 *     record t at  rec0 + t * fstr       rec0 = 4 (16-byte aligned records)
 *       group gi at gi * gstr            gstr = 8 + householder * head_k
 *         [0]                            alpha
 *         [1, 1 + householder)           beta_j
 *         [8 + j * head_k, +head_k)      k^_j
 *       [groups * gstr + j * head_v, +head_v)   v_j
 *
 * NemoChonk's head (head_k 128, head_v 64, householder 3): fstr 976, eight records a head.
 *
 * The core's tree acceptance (ADV_COMPACT, core/sched/advance_impl.h) moves records by the gated
 * delta net's record size (abi/rad_gdn_anchor.h), not this one: a GDP model's drafter is the serial
 * MTP head, whose accepted path is always the window's prefix, so nothing is ever moved. */
#ifndef RAD_GDP_ANCHOR_H
#define RAD_GDP_ANCHOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The first record's element offset (past the counts; at most 4 groups, head_v <= 128). */
#define RAD_GDP_ANCHOR_REC0 4
/* A group's header: alpha and up to four betas, padded so its keys start 32-byte aligned. */
#define RAD_GDP_ANCHOR_HDR 8

static inline int64_t rad_gdp_anchor_groups(int64_t head_v) { return (head_v + 31) / 32; }

/* Elements of one group's part of a record. */
static inline int64_t rad_gdp_anchor_gstr(int64_t head_k, int64_t householder) {
    return RAD_GDP_ANCHOR_HDR + householder * head_k;
}

/* Elements of one record. */
static inline int64_t rad_gdp_anchor_fstr(int64_t head_k, int64_t head_v, int64_t householder) {
    return rad_gdp_anchor_groups(head_v) * rad_gdp_anchor_gstr(head_k, householder) +
           householder * head_v;
}

/* Records a head's block holds, at most 16: the longest verify window, and the longest accepted
 * prefix, the form serves at this geometry. */
static inline int64_t rad_gdp_anchor_tmax(int64_t head_k, int64_t head_v, int64_t householder) {
    const int64_t f = rad_gdp_anchor_fstr(head_k, head_v, householder);
    const int64_t fit = f > 0 ? (head_v * head_k - RAD_GDP_ANCHOR_REC0) / f : 0;
    return fit < 16 ? fit : 16;
}

#ifdef __cplusplus
}
#endif
#endif /* RAD_GDP_ANCHOR_H */
