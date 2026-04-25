# Skill: FlashInfer-Bench Solution JSON Contract

## Required Fields

```json
{
  "name": "...",
  "definition": "...",
  "spec": {
    "language": "cuda",
    "entry_point": "kernel.cu::run",
    "destination_passing_style": true,
    "binding": "torch"
  },
  "sources": [
    {
      "path": "kernel.cu",
      "content": "..."
    }
  ]
}
```

## DPS Rule

Destination-passing style means the runner allocates outputs and passes them into `run`.

Do not return output tensors from the CUDA binding when DPS is expected.
