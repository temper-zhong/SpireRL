# Third-party code

The training foundation is [JustinoChan/AscensionAI](https://github.com/JustinoChan/AscensionAI),
MIT, copyright Justin Chan, pinned to commit `b34a2cd80088222be0a46285aee8e22aebf2ef55`.
[Setup](scripts/setup_runtime.py) checks it out locally under `external/AscensionAI/`
with its original LICENSE and bundled `spirecomm` license. The [SpireRL patch](scripts/ascensionai.patch)
adapts character handling, demonstration policies, protocol handling and checkpoint
validation. The wrapper, isolated runtime, seed scheduling and experiment controls
are local additions.

CommunicationMod v1.2.1 is downloaded from ForgottenArbiter's official GitHub
release and verified against SHA256
`12b99249eccfd5245ddb0b6b7575e1a1dfba0ce0ed6fad5bd5bbd4a303897ef5`.
ModTheSpire and BaseMod are copied from the user's existing Workshop installation.

Headless training uses the MIT-licensed [bpblakely/sts_lightspeed](https://github.com/bpblakely/sts_lightspeed)
fork of gamerpuppy/sts_lightspeed, revision `482b3ef29c93746ada7d6fd0fd16885d7cc30b1f`.
The source and its license are kept locally under `runtime/sts_lightspeed/`.

The optional [SpireNet v2.2](https://github.com/YuuLuo/spirenet/releases/tag/v2.2)
experiment imports the upstream PPO learner, rollout storage and reward code from
`external/spirenet-v2.2/py/` and reads its S39 configuration. SpireNet is MIT-licensed,
copyright 2026 YuuLuo. Keep the upstream LICENSE alongside the extracted source.
The adapter uses local STS1 observations and weights.

Local `runtime/` contains assets copied from the user's own game installation.
Do not redistribute that directory or include it in a source-code archive.
