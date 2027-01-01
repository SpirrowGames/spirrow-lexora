# S0 段階 2：測定の上限と撤去の手順（T-naysayer-tool-roundtrip-s0）

この文書は、本物の codex で check 1〜5 を測る前に書いておく手順です。根拠は次の 3 つです。

- msg-1336（human）：段階 2 の権限拡張の承認と条件 1〜4
- msg-1352（human）：測定専用 `codex_home` の承認（security）と条件 1〜5
- msg-1351（Einstein）：48 時間の期限で、測定の途中でもプロセスを止めて撤去する
- 2026-12-11 の human 判断（msg-1365 の (A)）：測定専用 tier に限り §7.4 の 1 回の実行ごとの固定上限と起動時の不等式を外し、silence watchdog だけで止める。条件として、本番の 502 / rate limit の兆候で測定を止める仕組みを測定プロセス側に自動で入れる

**この文書の承認だけでは測定を始めません。** 測定用 config（`config/s0_measurement.yaml`）が gate を通り、deploy request（msg-1336 条件 4）が記録され、§4 の条件がすべて満たされるまで、どの手順も実行しません。

## 0. 名前と置き場所

| もの | 値 |
|---|---|
| ホスト | Lexora の本番ホスト `{{HOST_SERVICES}}`（[[platform:infra-registry]]）（msg-1352） |
| 測定用 `codex_home` | `$S0_HOME`：本番の `codex.codex_home`（`config/lexora_config.yaml`）と同じ親ディレクトリの `codex-home-s0`。本番の `codex_home` は共有しない |
| 所有者と権限 | 本番と同じ service user、ディレクトリは `700`（msg-1352 条件 4） |
| 測定用 Lexora プロセス | `127.0.0.1:8119` だけで待ち受ける（8111 は本番の Cognilens の登録ポートなので使わない。msg-1402）。本番の unit とは別の transient unit `lexora-s0` |
| 測定用 config | `config/s0_measurement.yaml`。測定用の WorkingDirectory `$S0_WORK` に `config/lexora_config.yaml` として置く。`data/`（cost・decision・codex の DB と停止ファイル）も `$S0_WORK` の下にでき、本番とは分かれる |
| 測定用 tier | `s0-measure` だけ。codex backend に直接付く（fallback wrapper を通さない）ので、`codex_timeout_s` と起動時の不等式はこの経路に無い。`progress_silence_s: 180` で、止めるのは silence watchdog だけ |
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
- **その場で止める条件**（本番優先）：本番で次のどれかが 1 回でも出たら、測定を止めます。**人の監視には頼らず、測定プロセスが自動で止めます**（2026-12-11 の human 判断の条件。`src/lexora/s0/guard.py`、config の `s0_guard`）。
  - 測定プロセスは、本番の `http://127.0.0.1:8110/v1/naysayer/status` を 5 秒ごとと、各起動の直前に読みます。
  - 兆候として扱うもの：
    - naysayer 経路の 502（`NaysayerCodexUnavailable`）：`fallback_since` がある、`refused_since` が 1 以上、`mode` が `unavailable`
    - codex の `quota` 分類のエラー（usage limit / rate limit / 429）：`codex_disabled_reason` が `quota_hold`、または `quota_hold_until` がある
    - 本番の codex の latch、そのほか codex が閉じている状態：`codex_disabled_reason` がある
    - 本番の状態を読めない（接続できない、200 以外、形が違う）。分からないときは止めます
      - 「形が違う」は厳密に判定します（PR #140 gate 1 回目の指摘 1）。`mode`・`configured_mode`（`codex_only` であること）・`fallback_since`・`refused_since`・`codex.codex_disabled_reason`・`codex.quota_hold_until`・`codex.inflight_runs` のどれかが無い、または型が違えば兆候です。`mode` が `codex` 以外のときも兆候です
  - 兆候を見つけたら、実行中の測定を止め（codex exec は kill され、測定用 state DB に `aborted:cancelled` が残ります）、`$S0_WORK/data/s0-halted.json` を書きます。それ以降の起動はすべて断ります。プロセスを再起動しても、このファイルがある間は断ります。
  - streaming の実行も、chunk の合間（受け手が次の chunk を待っていない間）を含めて、実行が終わるまで止める対象です（PR #140 gate 1 回目の指摘 2）。
  - 停止ファイルが書けなかった場合（ディスクが一杯など）にも再起動で止まるように、もう 1 つ記録を持ちます（PR #140 gate 1 回目の指摘 3）。プロセスは本番の状態を最初に読む前（起動直後、最初の測定の起動より前）に `$S0_WORK/data/s0-halted.json.session` を書いて fsync し、書けなければプロセス自体が起動しません（PR #140 gate 2 回目の指摘 2）。このファイルは、兆候で止まらずに正常に終了したときにだけ消えます。起動時にこのファイルが残っていれば（兆候で止まった、停止ファイルが書けなかった、異常終了した）、止まった状態で始まります。再開するときは、決まったあとで人がこの 2 つのファイルを消します。
  - これは時間の上限ではありません。実行にかかった時間は見ません。
  - 止めたあと、残りの測定を再開するかどうかは、このスレッドで決めます。再開するときは、決まったあとで人が停止ファイルを消します。

## 3. 撤去の手順（msg-1352 条件 3）

**48 時間の期限が来たら、測定の途中でも、この手順を最初から行います。** 期限の時刻は、§1 のログインの時刻から数えて、開始時にこのスレッドに書きます。

### 3.0 期限で必ず動く仕組み（PR #137 gate 1・2 回目の指摘）

期限の保証は、機械でできる部分（手順 1〜5）と人の作業（手順 7）で、保証の中身が違います。それぞれ次のとおりです。

**(a) 機械の部分（手順 1〜5）：再起動しても残る撤去 unit。** transient unit（`systemd-run`）は再起動で消えるので使いません。§1 のログインの直後、測定用 unit を起動する前に、次の 2 つの unit ファイルを `/etc/systemd/system/` に置いて enable します。

```ini
# /etc/systemd/system/lexora-s0-teardown.service
[Unit]
Description=S0 measurement teardown (steps 1-5)
After=network-online.target

[Service]
Type=oneshot
Environment=S0_HOME=<§0 の $S0_HOME>
ExecStart=/bin/sh -c '/usr/local/libexec/lexora-s0-teardown >> /var/log/lexora-s0-teardown.log 2>&1'

[Install]
# 起動のたびに撤去する。測定中に再起動が起きたら、その時点で測定は終わり。
WantedBy=multi-user.target
```

```ini
# /etc/systemd/system/lexora-s0-teardown.timer
[Timer]
# T0 = §1 のログイン時刻（UTC）＋ 44 時間。開始時にこのスレッドに書いた値と同じもの。
OnCalendar=<T0+44h を YYYY-MM-DD HH:MM:SS UTC で>
Persistent=true

[Install]
WantedBy=timers.target
```

```sh
systemctl daemon-reload
systemctl enable lexora-s0-teardown.service lexora-s0-teardown.timer
systemctl start lexora-s0-teardown.timer
```

- **再起動したとき**：service が `multi-user.target` に enable されているので、起動のたびに手順 1〜5 が走ります。期限の前でも後でも、再起動のあとに測定用の認証情報がホストに残ることはありません。期限を過ぎてから起動した場合も同じで、`Persistent=true` の取りこぼし実行に頼りません（記録の無い timer で取りこぼし分が走るかは、ここでは確かめていないため）。測定用 unit `lexora-s0` は transient なので、再起動のあとは戻りません。
- **再起動しないとき**：timer がログイン時刻から 44 時間後に手順 1〜5 を走らせます（48 時間まで 4 時間の余裕）。
- **測定を始める前の確認**（§4 の開始条件）：次の 4 つを、出力を添えてこのスレッドに書きます。どれかが違えば始めません。
  1. `systemctl is-enabled lexora-s0-teardown.service lexora-s0-teardown.timer` がどちらも `enabled`
  2. `systemctl list-timers lexora-s0-teardown.timer` の NEXT が、書いた T0＋44 時間と一致する
  3. `systemd-analyze verify /etc/systemd/system/lexora-s0-teardown.{service,timer}` がエラーを出さない
  4. （条件 9）`/usr/local/libexec/lexora-s0-teardown` が、`PROD_WORK` の修正（msg-1519）を含む commit の `tools/s0_teardown.py` であること。あわせて、`systemctl show lexora-s0-teardown -p Environment` に出る `PROD_WORK` の値が、`systemctl show spirrow-lexora -p WorkingDirectory` の値と同じであること。報告するのはこの 1 つの値だけで、ほかの環境変数は書きません

`lexora-s0-teardown` は `tools/s0_teardown.py` を `/usr/local/libexec/lexora-s0-teardown` に置いたものです（標準ライブラリだけで動きます。手順 4 の本番設定の確認だけは、unit の `PROD_PYTHON` に書いた本番の virtualenv の python で `lexora.s0.verify_production` を動かします）。手順 4 の確認は本番の WorkingDirectory（`PROD_WORK`）から実行する。手で `verify_production` を実行するときも、同じ場所から実行する（loader は作業ディレクトリを基準に `ro_binds` を判定するので、`/` から実行すると本番に痕跡が無くても終了コード 2 になる。msg-1513・1516）。起動時に必須なのは、何を消すかを決める `S0_HOME`・`S0_WORK`・`S0_SERVICE_USER` だけです（パスである `S0_HOME`・`S0_WORK` は、絶対パスで `/` ではないことも確かめます）。`PROD_CONFIG`・`PROD_PYTHON`・`PROD_WORK` は必須で、絶対パスで書きます。`PROD_ENV_FILES` は省略できます（省略すると環境ファイルを使わずに確かめます）が、書いた項目はどれも絶対パスにします（相対パスだと、`PROD_WORK` で動く手順 4 と撤去 script の作業ディレクトリで読む手順 5 が別のファイルを見たり、本番の checkout の中の python を選んだりするため。PR #150 gate 1 回目）。`PROD_CONFIG`・`PROD_PYTHON`・`PROD_WORK` が無い・不正なとき、または `PROD_ENV_FILES` に相対パスの項目があるときは、それを使う手順 4・5 の確認が失敗になりますが、手順 3 と手順 4 の測定用 config の削除は実行されます。unit ファイルは `deploy/s0/` にあり、`<...>` を埋めてから置きます。script は手順 1〜5 をこの順にすべて実行し（前の手順が失敗しても、認証情報を消す手順 3 まで必ず進みます）、どれかの確認に失敗したら非 0 で終わります。すでに撤去済みなら確かめるだけで終わるので、何度走っても害はありません。`tests/test_s0_teardown.py` で固定しています。中身は次のとおりです。

1. `systemctl stop lexora-s0`（unit が無ければそのまま進む）。`CODEX_HOME=$S0_HOME` を持つプロセスが無いことと、測定用ポートで待ち受けが無いことを確かめる
2. service user で `CODEX_HOME=$S0_HOME codex logout`（失敗しても 3 に進む。トークンの実体は 3 で消える）
3. `$S0_HOME` を消し、残っていないことを確かめる（名前に `codex-home-s0` を含まない path は消さずに失敗にする）
4. `$S0_WORK/config/lexora_config.yaml`（測定用 config）を消す。測定の記録（`$S0_WORK/data/`）は残す。そのあと、本番の**実際に効く設定**を確かめる（PR #140 gate 1 回目の指摘 5）。本番 config を、本番の環境ファイルを適用したうえで、アプリ自身の loader（`create_settings`）で読み、どの codex backend も `tool_relay` が off で `progress_silence_s` が無いこと、`s0-measure` tier も `s0_guard` も測定用 `codex_home` も無いことを確かめる。YAML の書き方（`!!bool true`、`True`、flow mapping）や環境変数に左右されません。loader が読めない・断る場合も失敗です。環境ファイルの値は argv に載せず、検査側が自分で読みます
5. 文字列での二重の確認：本番 config と本番の環境ファイルに `s0-measure`・`codex-home-s0`・`s0_guard`・`progress_silence_s` が無いことを確かめる。本番 config や、指定した環境ファイルのどれかが読めない（無い、ディレクトリ、UTF-8 でない）場合は、飛ばさずに失敗にする（PR #140 gate 1 回目の指摘 4）。この場合も手順 1〜4 は実行済みです

結果は `/var/log/lexora-s0-teardown.log` に残ります。手で撤去を済ませた場合も、timer は止めずに発火させます。timer が発火してログで手順 1〜5 の成功を確かめたあとで、2 つの unit を disable して unit ファイルを外します（手順 8 の報告に含めます）。測定用 unit の `RuntimeMaxSec` は、これとは別の二重の止め具として残します。

**(b) 人の部分（手順 7、サーバ側 session の失効）：承認済みの代替手段が無ければ始めない。** サーバ側の session の失効は人にしかできないので、機械の仕組みでは期限を保証できません。そのため、期限の保証を次のように分けます。

- **(a) が保証するのは、ホスト上の撤去（手順 1〜5）だけです。** 手順 7 は (a) の保証に含みません。
- **手順 7 の期限は、測定を始める前に Takahito がこのスレッドで承認した代替手段で守ります。** 承認が無ければ、測定を始めません（§4）。
  - 通常の手段：測定は、Takahito がログインから撤去まで立ち会える 1 回のまとまった時間の中で行います（測定 4 時間以内 ＋ 撤去）。測定が終わったら（途中で止めた場合も）、Heisenberg はその場でこのスレッドに手順 7 を `HUMAN-TASK:` として出し、Takahito がその立ち会いの中で失効させます。
  - 代替手段（2026-12-22 承認済み（Takahito、本 thread msg-1479））：立ち会いが途中で切れた場合、Takahito はホストに入らずに、OpenAI のアカウント画面から「全端末からログアウト」を期限（ログイン時刻 ＋ 48 時間）までに行います。どの端末からでもできる操作なので、ホストに行けなくても期限を守れます。代わりに本番の session も失効するので、本番の naysayer は再ログイン（RUNBOOK H-2）と手順 6 まで止まります。§10 では fallback が無いため、その間の naysayer 呼び出しは 502 になります。承認には報告の条件が付いている。内容は §3 手順 7 を参照。
- 代替手段の案が承認されない場合、または別の手段が承認された場合は、承認された内容をこの節に書き直し、gate を通してから始めます。
- 手順 7 が期限までに済まなかった場合は、期限の時点でこのスレッドに報告します。これは手順の違反として扱い、事後の報告で済ませてよい例外ではありません。

1. **測定用プロセスと子プロセスを止める。**
   - `systemctl stop lexora-s0`（transient unit は cgroup ごと止まるので、子の `codex` も止まります）。
   - 確認：`CODEX_HOME=$S0_HOME` を環境に持つプロセスが残っていないこと（`/proc/*/environ` を調べる）。`127.0.0.1` の測定用ポートで待ち受けているプロセスが無いこと。
   - 期限を確実に守るため、unit は `RuntimeMaxSec`（ログイン時刻から 48 時間に届く値）を付けて起動します。これは測定用プロセス全体の期限で、1 回の codex の実行の上限（§7.4、goal で別に判断）とは別のものです。
2. **測定用 `CODEX_HOME` で logout する。** `CODEX_HOME=$S0_HOME codex logout`
3. **`codex_home` を消して、消えたことを確かめる。** `rm -rf $S0_HOME` のあと `test ! -e $S0_HOME`。
4. **flag を off にする。** 測定用 config を消し、本番の実際に効く設定（アプリの loader で読んだもの）で `tool_relay` が off であることを確かめる。
5. **本番 config に測定用 tier が無いことを確かめる。** 本番の `config/lexora_config.yaml` と、本番サービスの環境に、測定用 tier の名前が無いこと。
6. **本番がまだ通ることを確かめる。** 本番の `codex_home` で `verify_codex` を通す。
7. **サーバ側の session を失効させる（人の作業）。** `codex logout` がサーバ側の session を消したかは、こちらから確かめられません（msg-1350 §3）。そのため、Takahito が OpenAI のアカウント画面で、測定用ログインの session を失効させます。
   - 測定用の session だけを選べないときは、「全端末からログアウト」で本番の session も失効します。その場合は本番側で再ログインし（RUNBOOK H-2）、手順 6 をもう一度行います。
   - 立ち会いが途中で切れて §3.0 (b) の代替手段を使った場合（msg-1479 の条件）：代替手段を使った時刻と、再ログイン（RUNBOOK H-2）と手順 6 の両方が終わった時刻を、T-naysayer-tool-roundtrip-s0 に報告する。
8. 1〜7 の結果をこのスレッドに報告して完了です（msg-1336 条件 3）。

## 4. 始める前に止める条件（msg-1352 条件 5）

- §7.4 の固定上限の例外（goal）は 2026-12-11 に (A) で決まりました。範囲は測定専用 tier と 48 時間の中だけです。測定全体の 4 時間・30 回（§2）と撤去の期限（§3.0）はそのまま守ります。
- msg-1336 の承認範囲（測定専用 tier 1 つ、上流 host 1 つ、S0 harness からのみ、fixture と `spirrow-lexora@d8df116` の読み取りのみ、最長 48 時間）と食い違う点が見つかった。
- 測定用 tier が conductor と本番の naysayer 経路から呼べないこと（msg-1336 条件 1）：repo の側は `tests/test_s0_measurement_config.py` で固定しました（本番 config に測定用 tier も S0 の flag も無い、測定用プロセスは 127.0.0.1 だけで待ち受け `s0-measure` 以外を 404 にする、S0 の flag を持つ config は 127.0.0.1 と `s0_guard` が無いと起動しない）。conductor が測定用プロセスと別のホストで動いていることはテストでは示せないので、開始前にこのスレッドで確かめる。
- 手順 7 の期限を守る代替手段（§3.0 (b)）を、Takahito がこのスレッドでまだ承認していない。
- 撤去 unit の 3 つの確認（§3.0 (a)）を、出力を添えてこのスレッドにまだ書いていない。
- ADR-07・15・16・19・23・24・26 と §10 との照合を済ませ、その結果をこのスレッドにまだ載せていない（msg-1403 / msg-1404 で開始条件に追加）。
- 配置した後に、測定プロセスが `127.0.0.1:8119` で bind できたことをまだ確かめていない。8119 は services ホストの deploy registry に登録されたポート（8000・8110・8111・8112・8115）と重ならないことを `tests/test_s0_measurement_config.py::test_measurement_port_is_not_a_registered_service_port` で固定しているが、このテストの登録ポート一覧は 2026-12-14 時点（2026-12-12 にも同じ値）の registry を写した snapshot で、後から登録されたサービスは反映されない。配置の直前に registry を読み直して一覧を更新すること。また、registry に無いことは空いていることの証明ではない（msg-1403）。S0 harness の接続先も 8119 にする。
