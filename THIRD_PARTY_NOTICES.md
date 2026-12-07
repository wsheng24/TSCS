# Third-Party Notices

This repository uses or adapts material from the third-party projects listed
below. Unless an entry is marked TODO, its license name and copyright line are
copied from the license file in that project's source tree.

Every license verified below is the MIT License. Its full text is reproduced
once at the end of this file and applies to each MIT-licensed entry together
with that entry's copyright line.

## madrona_rl_envs

- Source: https://github.com/bsarkar321/madrona_rl_envs
- Use: Provides the Madrona-based Overcooked environment that this code runs
  on. It is not included in this repository; users install it separately.
  The R-MAPPO network code in `sp_fcp/` is adapted from its `train/MAPPO/`
  directory (see below).
- License: MIT License
- Copyright (c) 2023 Bidipta Sarkar

## Madrona

- Source: https://github.com/shacklettbp/madrona
- Use: The game engine that madrona_rl_envs is built on. It is not included
  in this repository; it is installed as part of madrona_rl_envs.
- License: MIT License
- Copyright (c) 2020-2023 Brennan Shacklett and contributors

## overcooked_ai

- Source: https://github.com/HumanCompatibleAI/overcooked_ai
- Use: The files in `layouts/` use the overcooked_ai layout format. Some are
  modified versions of layouts from overcooked_ai, and others were added for
  this project. overcooked_ai itself is not included in this repository; it is
  installed as part of madrona_rl_envs.
- License: MIT License
- Copyright (c) 2019 Center for Human-Compatible AI

## R-MAPPO network code (`sp_fcp/`)

- Use: The R-MAPPO network code in `sp_fcp/` is adapted from `train/MAPPO/` in
  madrona_rl_envs and is covered by the madrona_rl_envs entry above.
- TODO: `train/MAPPO/` in madrona_rl_envs appears to be derived from an
  earlier MAPPO implementation, but neither madrona_rl_envs nor any local copy
  records that project's source or license. Confirm the original project and
  copy its license name and copyright line from its license file before
  release.

## MIT License

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
