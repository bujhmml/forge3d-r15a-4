# Third-party notices

This miner is shakespeare1630/whimbrel-skerry @ ff66966 (round 14, https://github.com/shakespeare1630/whimbrel-skerry), used
under the MIT License below. Its requests, the order of its steps, its edit format and its credit planner are unchanged. We
added what chooses between versions and what guards the run: a comparer that reads the photo and the four front renders
(`miner404/picker.py`, `miner404/compare.py`, `miner404/weights`) and decides whether an edit is kept, which parts of it are
kept (`miner404/pieces.py`) and how the finished object leans and turns (`miner404/chooser.py`, `miner404/pose.py`); questions
about the height of the camera (`miner404/camera.py`); edits made from the credits its planner leaves (`miner404/rest.py`); a
limit for renders that end their renderer every time.

The weights in `miner404/weights` were trained from DINOv2 (https://github.com/facebookresearch/dinov2), Copyright (c) Meta
Platforms, Inc. and affiliates, licensed under the Apache License, Version 2.0. We changed them by training; a copy of the
license is in `miner404/weights/LICENSE`. In a part of the training they learned to predict the outputs of the vision part of
GLM-4.6V-Flash (https://huggingface.co/zai-org/GLM-4.6V-Flash, MIT License); no weights or code of that model are included.

What follows is the notice of shakespeare1630/whimbrel-skerry.

This miner builds on Olauge-Secret/gadwall-tarn-wick @ 88d49dd (round 12). Changes from it: gpt-6.3 short edits from
round 1 on that name the lines they change by number, planned round by round from the credits left; planner costs
measured from recorded rounds on large photos; slow renders that succeed no longer count as failures; a final call
that chooses the object's forward lean. The late edit phase and its edits by line number follow ideas published in
Olauge-Secret/knot-gill-scar (round 13). The code is our own; parts of the request text for edits by line number are
adapted from there. The lean choice is adapted from `lean.py` in Olauge-Secret/knot-gill-scar and
bujhmml/forge3d-r13d-1 (round 13): the question, the answer format and the order of the sheets come from there, with
changes. The lean for tall objects and the check on the drawn size are our own. The settings of the late edits (one
request for all of them, the room a high edit needs, no closing edit) follow bottleneck-earbud/sanderling-tarn-wick
(round 13). The request text of the late edits is adapted from Olauge-Secret/knot-gill-scar (round 13); the code of
these settings is our own. The first draft by the model of the edits, with edits from round 1 on, is our own arrangement.

`miner404/patch.py` and the SEARCH/REPLACE edit request text in `miner404/prompts.py` come from a
project released under the MIT License below.

MIT License

Copyright (c) 2026 The authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
