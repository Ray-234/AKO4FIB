# Skill: Beam Search For Kernel Optimization

## Purpose

Explore multiple optimization branches without uncontrolled MCTS complexity.

## Initial Settings

```text
beam_width = 4
max_depth = 5
expand_per_node = 2
```

## Node Score

```text
score = mean_speedup
      + profile_bonus
      + stability_bonus
      - regression_penalty
      - complexity_penalty
```

## Stop Branch When

- Build fails repeatedly.
- Correctness fails repeatedly.
- Three expansions show no improvement.
- Profile bottleneck worsens without explanation.
