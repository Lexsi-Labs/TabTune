# ChakraTS: Third-Party Attribution

Built with ChakraTS-OS by YHat Labs

This directory vendors the inference code of ChakraTS, the time series forecasting foundation model
developed by YHat Labs (Forum Software, Inc.). The code is distributed under the Apache License 2.0,
copied verbatim in `LICENSE`, with the upstream `NOTICE`.

- Source repository: https://github.com/yhatlabs/yhatmodels
- Version: yhatmodels 0.1.3 (tag `v0.1.3`)
- Pretrained weights: https://huggingface.co/yhatlabs/ChakraTS-OS-10M

## Weights

The weights are not part of this directory. ChakraTS-OS-10M is released under the Chakra
Non-Commercial Model License, Version 1.0
(https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md): free for research, personal
use, internal evaluation for up to 90 days and competitions; production use, client work and hosted
services need a commercial licence from YHat Labs (licensing@yhatlabs.com). Anything distributed or
shown publicly must say "Built with ChakraTS-OS by YHat Labs" and link to the licence.

The first download asks for a one-time licence acceptance with a yhatlabs.com account. Local folders
and copies already in the Hugging Face cache are not checked.

## Modifications

None to the code's behaviour. Every file of `src/yhatmodels` is copied as released, upstream headers
included; the only edit is the package path:

- `from yhatmodels... import` becomes `from tabtune.models.chakrats... import`;
- `import yhatmodels` becomes `import tabtune.models.chakrats as yhatmodels`;
- the two module paths `__init__.py` imports lazily (`"yhatmodels.ts"`) become `"tabtune.models.chakrats.ts"`.

Messages, defaults and the licence flow are upstream's, so they still name `yhatmodels` (for example
`yhatmodels accept-license`). The token and the licence cache (`~/.cache/yhatmodels`) are shared with an installed
`yhatmodels`.

TabTune-specific behaviour (the `yhat_token` check and error hints) lives in
`tabtune/models/TimeSeries/chakrats.py`.

To update: copy the new upstream package over this folder, apply the three path edits above, and check that every
file differs from upstream only in those lines:

```bash
for f in $(cd "$UPSTREAM" && find . -name "*.py"); do
  diff <(sed 's/tabtune\.models\.chakrats/yhatmodels/g; s/import yhatmodels as yhatmodels/import yhatmodels/' "$f") "$UPSTREAM/$f"
done
```
