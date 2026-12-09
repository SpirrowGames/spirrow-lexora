# S0 段階 2：測定の上限と撤去の手順（T-naysayer-tool-roundtrip-s0）

この文書は、本物の codex で check 1〜5 を測る前に書いておく手順です。根拠は次の 3 つです。

- msg-1336（human）：段階 2 の権限拡張の承認と条件 1〜4
- msg-1352（human）：測定専用 `codex_home` の承認（security）と条件 1〜5
- msg-1351（Einstein）：48 時間の期限で、測定の途中でもプロセスを止めて撤去する

**この文書の承認だけでは測定を始めません。** §7.4 の固定上限の例外（goal）が決まり、測定用 config が gate を通り、deploy request（msg-1336 条件 4）が記録されるまで、どの手順も実行しません。

## 0. 名前と置き場所

| もの | 値 |
|---|---|
| ホスト | Lexora の本番ホスト `{{HOST_SERVICES}}`（[[platform:infra-registry]]）（msg-1352） |
| 測定用 `codex_home` | `$S0_HOME`：本番の `codex.codex_home`（`config/lexora_config.yaml`）と同じ親ディレクトリの `codex-home-s0`。本番の `codex_home` は共有しない |
| 所有者と権限 | 本番と同じ service user、ディレクトリは `700`（msg-1352 条件 4） |
| 測定用 Lexora プロセス | `127.0.0.1` だけで待ち受ける。本番の unit とは別の transient unit `lexora-s0` |
| 読める範囲 | 合成 fixture と `git archive d8df116` で書き出した spirrow-lexora（`.git` を含まない） |
| 実行する側 | S0 harness。ファイルの読み取りは `tools/s0_readonly_tools.py` だけが行う |

`codex_home` と `auth.json` が harness から読めないことは、`tests/test_s0_readonly_tools.py` で固定しています（msg-1348 §1'）。

## 1. ログイン直後の本番確認（msg-1352 条件 1）

Takahito がいる時間に行います。

1. Takahito が service user として `CODEX_HOME=$S0_HOME codex login --device-auth` を実行する。
2. **直後に**、本番の `codex_home` で `python -m lexora.tools.verify_codex` を本番サービスの環境で実行する（RUNBOOK §「verify」の `env -i` の例のとおり）。
3. 本番が通らなかったら、測定は中止です。
   1. `CODEX_HOME=$S0_HOME codex logout`
   2. 本番の `codex_home` で再ログインし（RUNBOOK H-2）、`verify_codex` を通す
   3. このスレッドに報告する
4. 通ったら、測定用 `codex_home` について data-controls の記録と `verify_codex` を別に取る。

## 2. 利用枠の上限（msg-1352 条件 2）

利用枠は本番の naysayer と同じ ChatGPT Pro です。本番を優先します。

- **`codex exec` の起動は合計 30 回まで。** 再試行も 1 回と数えます。check ごとの見込みは次のとおりです。合計が 30 に届いたら、残りの check は未確認として報告します。
  - check 1（往復 3 種と範囲外拒否）：8 回
  - check 2（組み込みツールの無効化、`verify_codex` を含む）：4 回
  - check 3（watchdog。進む実行と固まる実行）：6 回
  - check 4（redaction と fail-closed）：6 回
  - check 5（障害注入）：6 回
- **測定にかける時間は合計 4 時間まで**（48 時間の期限の中で数えます）。
- **時間帯**：本番の naysayer が少ない時間帯に行います。開始前に、本番の naysayer に処理中の要求が無いこと、直前 1 時間に要求が少ないことを、本番の cost 記録で確かめます。
- **その場で止める条件**（本番優先）：本番で次のどれかが 1 回でも出たら、測定用プロセスを止めます（§3 の手順 1）。
  - naysayer 経路の 502（`NaysayerCodexUnavailable`）
  - codex の `quota` 分類のエラー（`CodexQuotaError`。usage limit / rate limit / 429）
  - 本番の codex の latch
  - 止めたあと、残りの測定を再開するかどうかは、このスレッドで決めます。

## 3. 撤去の手順（msg-1352 条件 3）

**48 時間の期限が来たら、測定の途中でも、この手順を最初から行います。** 期限の時刻は、§1 のログインの時刻から数えて、開始時にこのスレッドに書きます。

### 3.0 期限で必ず動く仕組み（PR #137 gate 1 回目の指摘 3）

期限に人がいなくても撤去が進むように、手順 1〜5（機械でできる部分）と手順 7（人の作業）を分けて、次のように用意します。

**(a) 機械の部分：撤去タイマー。** §1 のログインの直後、測定用 unit を起動する前に、次の transient timer を仕掛けます。発火はログイン時刻から **44 時間後**です（48 時間まで 4 時間の余裕を残し、手順 7 をその中に収めるため）。

```sh
# T0 = §1 のログイン時刻（UTC）。開始時にこのスレッドに書いた値と同じもの。
systemd-run --unit=lexora-s0-teardown --on-calendar="$(date -u -d "$T0 + 44 hours" '+%Y-%m-%d %H:%M:%S UTC')"   --property=User=root --setenv=S0_HOME="$S0_HOME"   /bin/sh -c '/usr/local/libexec/lexora-s0-teardown > /var/log/lexora-s0-teardown.log 2>&1'
```

`lexora-s0-teardown` は手順 1〜5 をこの順に実行し、各手順の確認に失敗したら非 0 で終わる script です。中身は次のとおりで、測定用 config を入れる PR で同じものを置き、gate を通します（それまでは測定を始めません。§4）。

1. `systemctl stop lexora-s0`。`CODEX_HOME=$S0_HOME` を持つプロセスが無いことと、測定用ポートで待ち受けが無いことを確かめる
2. service user で `CODEX_HOME=$S0_HOME codex logout`（失敗しても 3 に進む。トークンの実体は 3 で消える）
3. `rm -rf "$S0_HOME"` のあと `test ! -e "$S0_HOME"`
4. 測定用 config を消し、`tool_relay` が on の tier がどの config にも無いことを確かめる
5. 本番 config と本番サービスの環境に測定用 tier の名前が無いことを確かめる

結果は `/var/log/lexora-s0-teardown.log` に残ります。手で撤去を済ませた場合も、このタイマーは止めずに発火させます（すでに無いものを確かめるだけなので、2 回目の実行は害がありません）。測定用 unit の `RuntimeMaxSec` は、これとは別の二重の止め具として残します。

**(b) 人の部分：session の失効（手順 7）。** サーバ側の session の失効は人にしかできないので、期限に人がいることを当てにせず、次のように前倒しします。
- 測定は、Takahito がログインから撤去まで立ち会える 1 回のまとまった時間の中で行います（測定 4 時間以内 ＋ 撤去）。§1 の開始時に、その時間を立ち会えることをこのスレッドで確かめてから始めます。確かめられなければ始めません。
- 測定が終わったら（途中で止めた場合も）、Heisenberg はその場でこのスレッドに手順 7 を `HUMAN-TASK:` として出し、Takahito がその立ち会いの中で失効させます。
- 立ち会いが途中で切れて手順 7 が残った場合：(a) のタイマーが 44 時間後に手順 1〜5 を行い、ホストからトークンの実体は消えます。それでも手順 7 が期限までに済む保証はありません。残るのは、「ホストに無いトークンのサーバ側 session が、失効されるか有効期限が来るまで生きている」という状態です。この状態になったら、期限の前にこのスレッドに書き、Takahito の手順 7 を待ちます。

1. **測定用プロセスと子プロセスを止める。**
   - `systemctl stop lexora-s0`（transient unit は cgroup ごと止まるので、子の `codex` も止まります）。
   - 確認：`CODEX_HOME=$S0_HOME` を環境に持つプロセスが残っていないこと（`/proc/*/environ` を調べる）。`127.0.0.1` の測定用ポートで待ち受けているプロセスが無いこと。
   - 期限を確実に守るため、unit は `RuntimeMaxSec`（ログイン時刻から 48 時間に届く値）を付けて起動します。これは測定用プロセス全体の期限で、1 回の codex の実行の上限（§7.4、goal で別に判断）とは別のものです。
2. **測定用 `CODEX_HOME` で logout する。** `CODEX_HOME=$S0_HOME codex logout`
3. **`codex_home` を消して、消えたことを確かめる。** `rm -rf $S0_HOME` のあと `test ! -e $S0_HOME`。
4. **flag を off にする。** 測定用 config を消し、`tool_relay` が on の tier がどの config にも無いことを確かめる。
5. **本番 config に測定用 tier が無いことを確かめる。** 本番の `config/lexora_config.yaml` と、本番サービスの環境に、測定用 tier の名前が無いこと。
6. **本番がまだ通ることを確かめる。** 本番の `codex_home` で `verify_codex` を通す。
7. **サーバ側の session を失効させる（人の作業）。** `codex logout` がサーバ側の session を消したかは、こちらから確かめられません（msg-1350 §3）。そのため、Takahito が OpenAI のアカウント画面で、測定用ログインの session を失効させます。
   - 測定用の session だけを選べないときは、「全端末からログアウト」で本番の session も失効します。その場合は本番側で再ログインし（RUNBOOK H-2）、手順 6 をもう一度行います。
8. 1〜7 の結果をこのスレッドに報告して完了です（msg-1336 条件 3）。

## 4. 始める前に止める条件（msg-1352 条件 5）

- §7.4 の固定上限の例外（goal）がまだ決まっていない。
- msg-1336 の承認範囲（測定専用 tier 1 つ、上流 host 1 つ、S0 harness からのみ、fixture と `spirrow-lexora@d8df116` の読み取りのみ、最長 48 時間）と食い違う点が見つかった。
- 測定用 tier が conductor と本番の naysayer 経路から呼べないことを、テストでまだ確かめていない（msg-1336 条件 1）。
