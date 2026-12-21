# ModelScope public pages

Public pages created for the submission:

- [Project (model) page](https://modelscope.cn/models/Coiss520/agentic-kvsim)
- [Derived trace dataset page](https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace)
- [GitHub repository](https://github.com/Coiss520/agentic-kvsim)

## Upload cards

- [model-repo/README.md](model-repo/README.md): project page README for the
  ModelScope model/project repository.
- [model-repo/description.txt](model-repo/description.txt): short project
  description used on the model creation form.
- [dataset-repo/README.md](dataset-repo/README.md): dataset card for the
  ModelScope dataset repository.
- [dataset-repo/description.txt](dataset-repo/description.txt): dataset
  description used on the dataset creation form.

The dataset repository should contain the public derived release
`data/release/agentx_weka_6trace_agentic_trace_qwen.json` (74 conversations /
658 turns) as the zipped upload package
`agentx_weka_6trace_agentic_trace_qwen.zip` plus its dataset README.  The zip
contains the canonical JSON; the dataset page's file validation expects data
file extensions such as `.jsonl`/`.zip`.  Raw AgentX/Weka data, registration
materials, local model caches, and run outputs are not part of either public
repository.

Do not upload the project card (`model-repo/README.md`) as the dataset README.
Use `dataset-repo/README.md`, which starts with YAML front matter declaring
`license` and `tasks` for the ModelScope dataset metadata validator.

The model page is currently marked "预发布" by ModelScope because a model
repository normally requires model weights/structure files; this project is a
tool repository and does not publish weights.  Do not upload placeholder
weights.  Use the dataset page plus GitHub as the required public artifacts,
or ask the Mentor whether a 创空间/project page is the expected ModelScope
presentation.

## Visibility note

The ModelScope project page and dataset page must both be public.  The dataset
creation form originally defaulted to "非公开数据集"; verify that the final
page is visible without login.
