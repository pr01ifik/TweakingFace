#!/bin/bash
# Verifies every L("key") used in app/Sources exists in en, fr and es Localizable.strings.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/app/Sources"
RES="$ROOT/app/Resources"
keys=$(grep -rhoE 'L\("[^"]+"' "$SRC" | sed -E 's/^L\("//; s/"$//' | sort -u)
fail=0
total=$(echo "$keys" | wc -l | tr -d ' ')
for lang in en fr es; do
  file="$RES/$lang.lproj/Localizable.strings"
  if [ ! -f "$file" ]; then echo "MISSING FILE: $file"; fail=1; continue; fi
  if ! plutil -lint "$file" >/dev/null 2>&1; then echo "INVALID SYNTAX: $file"; fail=1; fi
  while IFS= read -r k; do
    esc=$(printf '%s' "$k" | sed 's/[.[\*^$]/\\&/g')
    if ! grep -qE "^\"$esc\" *= *\"" "$file"; then echo "[$lang] missing key: $k"; fail=1; fi
    done <<< "$keys"
  # also report empty translations
  if grep -qE '= *"";' "$file"; then echo "[$lang] has empty translations"; fail=1; fi
done
if [ $fail -eq 0 ]; then echo "l10n OK: $total keys present in en, fr, es"; else echo "l10n FAILED"; fi
exit $fail
