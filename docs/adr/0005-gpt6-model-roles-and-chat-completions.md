# 0005. GPT-6 系への移行で、モデルを役割で選び、チャットボットは Chat Completions のまま推論なしで動かす

## Context
Issue #153 で、AI 機能のモデルを gpt-4o-mini から OpenAI の GPT-6 系（`gpt-6-luna` / `gpt-6.1-sol`）に切り替える。2026-10-16 に実際に API を呼んで確かめたところ、GPT-6 系はどちらも推論モデルで、Chat Completions で次の制約があった。

- `max_tokens` は 400 になる。`max_completion_tokens` を使う必要がある。
- `temperature` を既定値（1）以外にできるのは、`reasoning_effort: none` のときだけである。
- 関数呼び出し（tools）を使えるのは、`gpt-6-luna` の `reasoning_effort: none` のときだけである。`gpt-6.1-sol` は `none` を受け付けないので、Chat Completions では tools を使えない。推論しながら tools を使うには Responses API が必要になる。

チャットボットのエージェント（`backend/app/services/chatbot/agent/runner.py`）は、Chat Completions の tools で分析値とマニュアルを引いている。

## Decision
1. 利用者が選ぶのはモデル ID ではなく役割（**既定モデル** / **高精度モデル**）とする。フロントは役割名（`standard` / `precise`）だけを送る。モデル ID・`reasoning_effort`・`temperature` を送るかどうか・出力上限は、バックエンドの 1 か所で役割ごとに決める。古いモデル ID（`gpt-4o-mini` など）を受け取った場合は、エラーにせず既定モデルとして扱う。
2. チャットボットは Chat Completions のまま、`gpt-6-luna` の `reasoning_effort: none` で動かす。高精度モデルはチャットボットでは選べない。
3. Responses API への移行は、評価で luna `none` のチャットボットが gpt-4o-mini より悪化した場合にだけ、別の issue で行う。

## Consequences
- effort と temperature は組で決まるため、ID だけでは呼び出しを組み立てられない。役割にすることで、この組をバックエンドに閉じ込められる。モデル ID を変えるときにフロントを変えずに済む。
- チャットボットは推論なしで答える。AI 解説（推論あり）とチャットの答えで、読み取りの精度に差が出る可能性がある。
- チャットで推論を使いたくなったら、エージェントのメッセージ形式・構造化出力の指定・usage の読み方・トレース・評価の差し替え（`cross_screen/capture.py`）を Responses API 向けに作り直す必要がある。
