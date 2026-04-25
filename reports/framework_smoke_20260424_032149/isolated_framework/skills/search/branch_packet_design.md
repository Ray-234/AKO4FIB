# Skill: Branch Packet Design

## Purpose

Give subagents enough context to generate one useful candidate patch without letting them change the whole system.

## Required Fields

```text
branch_id
task
parent_variant
hypothesis
allowed_files
forbidden_changes
relevant_skills
doc_snippets
code_examples
eval_commands
success_criteria
```

## Rule

Subagents generate code. Main agent evaluates and chooses.
