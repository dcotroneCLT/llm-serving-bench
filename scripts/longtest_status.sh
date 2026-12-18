#!/usr/bin/env bash
# longtest_status.sh -- read-only status of the extension LONG TEST.
#
# Safe to run from any second SSH session while run_longtest.sh is live: it only
# READS state/manifest/log files and `docker ps`, never touches the run. Every
# step degrades gracefully (missing file -> say so, keep going) so a half-written
# run dir never makes the viewer fail, and it then exits 0. The one exception is
# a campaign descriptor that cannot be read: that exits 2, because showing some
# other campaign's state would be worse than showing nothing.
#
# Usage:  bash scripts/longtest_status.sh [--campaign-yaml <path>]
#
# Defaults to the DoW SCREENING campaign (the 13-week unattended run); pass
# --campaign-yaml to view the long test or the validation campaign instead.

# Deliberately NOT set -e: a viewer must never abort on a missing/partial file.
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Default to the DoW screening campaign -- the one the operator actually babysits
# for 13 weeks. --campaign-yaml overrides (long test / validation).
CAMPAIGN_YAML="$REPO_ROOT/campaigns/extension/dow_campaign.yaml"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --campaign-yaml) CAMPAIGN_YAML="${2:?--campaign-yaml requires a path}"; shift 2 ;;
        --campaign-yaml=*) CAMPAIGN_YAML="${1#*=}"; shift ;;
        -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
done

# The descriptor is read with awk, not PyYAML, so the viewer gives the same
# answer in any Python environment. It used to parse the yaml with python3 and,
# when PyYAML was missing (e.g. conda `base` instead of `wosar`), fall back in
# silence to dow_campaign_state.json: on 2026-12-10 that displayed the CLOSED
# screening campaign in place of the requested rerun window. A descriptor that
# cannot be read is now an error (exit 2), never a different campaign's state.
yaml_top_scalar() {
    # A top-level `key: value` scalar (campaign yaml keys are unindented). The
    # value loses a trailing comment, surrounding quotes, trailing blanks and a
    # CR, so a hand-edited or CRLF descriptor resolves to the same path.
    local file="$1" key="$2"
    awk -F': *' -v k="$key" '
        $1==k { v=$0; sub(/^[^:]*: */,"",v); sub(/\r$/,"",v); sub(/[[:space:]]+#.*/,"",v);
                sub(/[[:space:]]+$/,"",v); gsub(/^["'\'']|["'\'']$/,"",v); print v; exit }
    ' "$file" 2>/dev/null
}
if [ ! -f "$CAMPAIGN_YAML" ] || [ ! -r "$CAMPAIGN_YAML" ]; then
    echo "[longtest-status] ERROR: campaign yaml not readable: $CAMPAIGN_YAML" >&2
    exit 2
fi
CAMPAIGN_DIR="$(cd "$(dirname "$CAMPAIGN_YAML")" && pwd)"
CAMPAIGN_ID="$(yaml_top_scalar "$CAMPAIGN_YAML" "campaign_id")"
if [ -z "$CAMPAIGN_ID" ]; then
    echo "[longtest-status] ERROR: could not read campaign_id from $CAMPAIGN_YAML (is it a campaign descriptor?)" >&2
    exit 2
fi
RUNS_ROOT="$(yaml_top_scalar "$CAMPAIGN_YAML" "runs_root")"
# The state file is resolved exactly as campaign.py does: state_file relative to
# the descriptor's directory, default state/campaign_state.json. Logs and
# ALERT.json live next to it. Never a hardwired directory or name, which could
# show another campaign's queue.
STATE_REL="$(yaml_top_scalar "$CAMPAIGN_YAML" "state_file")"
STATE_REL="${STATE_REL:-state/campaign_state.json}"
case "$STATE_REL" in
    /*) STATE_FILE="$STATE_REL" ;;
    *)  STATE_FILE="$CAMPAIGN_DIR/$STATE_REL" ;;
esac
STATE_DIR="$(dirname "$STATE_FILE")"
LOG_DIR="$STATE_DIR/logs"

section() { echo ""; echo "== $* =="; }
note()    { echo "  $*"; }

echo "[longtest-status] $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[longtest-status] campaign_id=$CAMPAIGN_ID  descriptor=$(basename "$CAMPAIGN_YAML")  state=$(basename "$STATE_FILE")"

# A state file written by a different campaign (a shared or mistyped state_file)
# must not be listed under this campaign's name.
STATE_OWNER=""
if [ -f "$STATE_FILE" ]; then
    STATE_OWNER="$(python3 -c "
import json, sys
print(json.load(open(sys.argv[1])).get('campaign_id') or '')" "$STATE_FILE" 2>/dev/null || true)"
fi
STATE_FOREIGN=0
if [ -n "$STATE_OWNER" ] && [ "$STATE_OWNER" != "$CAMPAIGN_ID" ]; then
    STATE_FOREIGN=1
fi

# --- operator alert (item 5): surface state/ALERT.json if the campaign left one ---
ALERT_FILE="$STATE_DIR/ALERT.json"
section "operator alert"
if [ -f "$ALERT_FILE" ]; then
    python3 -c "
import json
a = json.load(open('$ALERT_FILE'))
print(f\"  ** {a.get('event','?')} on {a.get('run_key') or '-'} at {a.get('ts','?')}\")
print(f\"     reason: {a.get('reason','?')}\")
closed = False
try:
    st = json.load(open('$STATE_FILE'))
    closed = st.get('state') == 'CLOSED' and st.get('campaign_id') == a.get('campaign_id')
except Exception:
    pass
if a.get('campaign_id') not in (None, '$CAMPAIGN_ID'):
    print(f\"     (alert belongs to campaign {a.get('campaign_id')}, not $CAMPAIGN_ID; next command not shown)\")
elif closed:
    print('     next:   none -- this campaign is CLOSED (do not resume)')
else:
    print(f\"     next:   {a.get('next_command','?')}\")
" 2>/dev/null || note "ALERT.json present but unreadable ($ALERT_FILE)"
else
    note "no ALERT.json (no campaign-fatal / failure / interrupt recorded)"
fi

# --- per-run status ---
section "campaign state"
if [ "$STATE_FOREIGN" = 1 ]; then
    note "** ERROR: $STATE_FILE belongs to campaign '$STATE_OWNER', not '$CAMPAIGN_ID'."
    note "** Its runs are NOT shown. Check state_file in $(basename "$CAMPAIGN_YAML")."
elif [ -f "$STATE_FILE" ]; then
    python3 -c "
import json
s = json.load(open('$STATE_FILE'))
if s.get('state') == 'CLOSED':
    print(f\"  ** CLOSED at {s.get('closed_at')}: {s.get('closed_reason')}\")
    print(f\"  ** do NOT start or resume this campaign; evidence preserved in {s.get('closed_evidence_dir')}\")
runs = s.get('runs', {})
if not runs:
    print('  (no runs recorded yet)')
for k, v in sorted(runs.items()):
    print(f\"  {k}: {v.get('status','?')} (attempts={v.get('attempts','?')}, rc={v.get('last_rc','?')})\")
" 2>/dev/null || note "(could not parse $STATE_FILE)"
else
    note "no state file yet ($STATE_FILE)"
fi

# --- current run (the one marked running) ---
section "current run"
RUN_KEY=""
ATTEMPT=""
if [ "$STATE_FOREIGN" = 0 ] && [ -f "$STATE_FILE" ]; then
    read -r RUN_KEY ATTEMPT < <(python3 -c "
import json
s = json.load(open('$STATE_FILE'))
for k, v in s.get('runs', {}).items():
    if v.get('status') == 'running':
        print(k, v.get('attempts', 1)); break
" 2>/dev/null || true)
fi

if [ -z "$RUN_KEY" ]; then
    note "no run currently marked 'running'"
else
    note "run_key=$RUN_KEY attempt=$ATTEMPT"
    RUN_DIR="$RUNS_ROOT/${CAMPAIGN_ID}_${RUN_KEY}"
    MANIFEST="$RUN_DIR/manifest.json"
    ATTEMPT_LOG="$LOG_DIR/${CAMPAIGN_ID}_${RUN_KEY}_attempt${ATTEMPT}.log"
    note "run_dir=$RUN_DIR"

    # elapsed vs duration_s from the live manifest.
    if [ -f "$MANIFEST" ]; then
        python3 -c "
import json, time
m = json.load(open('$MANIFEST'))
start = m.get('started_at_unix'); dur = m.get('duration_s')
if start and dur:
    el = time.time() - float(start); dur = float(dur)
    pct = (el / dur * 100.0) if dur > 0 else 0.0
    print(f'  elapsed {el/3600:.1f}h / {dur/3600:.1f}h ({pct:.0f}%)')
else:
    print('  manifest present but missing started_at_unix/duration_s')
" 2>/dev/null || note "(could not parse manifest)"
    else
        note "no live manifest yet ($MANIFEST)"
    fi

    # last heartbeat line from the per-attempt log.
    if [ -f "$ATTEMPT_LOG" ]; then
        HB="$(grep 'progress:' "$ATTEMPT_LOG" 2>/dev/null | tail -1 || true)"
        [ -n "$HB" ] && note "last heartbeat: $HB" || note "no heartbeat line yet (first is at ~30 min)"
    else
        note "no per-attempt log yet ($ATTEMPT_LOG)"
    fi

    # last disk_usage.csv row.
    DISK_CSV="$RUN_DIR/disk_usage.csv"
    if [ -f "$DISK_CSV" ]; then
        note "disk_usage header: $(head -1 "$DISK_CSV" 2>/dev/null || true)"
        note "disk_usage last:   $(tail -1 "$DISK_CSV" 2>/dev/null || true)"
    else
        note "no disk_usage.csv yet ($DISK_CSV)"
    fi

    # last 3 launch_cell log lines (streamed into the per-attempt log).
    section "last launch_cell lines"
    if [ -f "$ATTEMPT_LOG" ]; then
        tail -3 "$ATTEMPT_LOG" 2>/dev/null | sed 's/^/  /' || note "(could not read $ATTEMPT_LOG)"
    else
        note "no per-attempt log yet"
    fi
fi

# --- engine containers (one-liner): dyn_* (Dynamo), val_* (Triton, vLLM) ---
section "engine containers (dyn_*, val_*)"
if command -v docker >/dev/null 2>&1; then
    DYN="$(docker ps --format '{{.Names}} {{.Status}}' 2>/dev/null | grep -E '^(dyn_|val_)' || true)"
    [ -n "$DYN" ] && echo "$DYN" | sed 's/^/  /' || note "none running"
else
    note "docker not available"
fi

exit 0
