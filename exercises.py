"""Complete the two analysis functions. Each receives already validated input."""


def group_signal(groups):
    """Count all_correct, all_wrong and mixed groups for each training step.

    groups maps (step, question_id) to the binary correctness rewards for that group.
    Return a dict keyed by step. Each value has the three count fields above,
    including zero counts. Count each group once.
    """
    counts_by_step = {}
    for (step, _), rewards in groups.items():
        counts = counts_by_step.setdefault(
            step, {"all_correct": 0, "all_wrong": 0, "mixed": 0}
        )
        if all(rewards):
            counts["all_correct"] += 1
        elif any(rewards):
            counts["mixed"] += 1
        else:
            counts["all_wrong"] += 1
    return counts_by_step


def coverage_transitions(base, grpo):
    """Count retained, gained, lost and neither at the observed eight-draw budget.

    Both inputs map the same question IDs to counts of passing draws. Return
    a dict with all four fields. Also return gained_ids and lost_ids as sorted
    lists to help locate the corresponding rollouts.
    """
    counts = {"retained": 0, "gained": 0, "lost": 0, "neither": 0}
    gained_ids = []
    lost_ids = []
    for question_id, base_count in base.items():
        grpo_count = grpo[question_id]
        if base_count > 0 and grpo_count > 0:
            counts["retained"] += 1
        elif grpo_count > 0:
            counts["gained"] += 1
            gained_ids.append(question_id)
        elif base_count > 0:
            counts["lost"] += 1
            lost_ids.append(question_id)
        else:
            counts["neither"] += 1
    return {**counts, "gained_ids": sorted(gained_ids), "lost_ids": sorted(lost_ids)}
