#!/bin/sh
# Seed the demo workspace on first start (synthetic data only), then run whatever command was given.
set -e
if [ "${NF_SEED_DEMO:-1}" = "1" ] && [ ! -f "$NEURALFOUNDRY_HOME/db/catalog.sqlite" ]; then
  echo "first start: building the demo workspace in $NEURALFOUNDRY_HOME (synthetic data, takes about half a minute)"
  nf --workspace "$NEURALFOUNDRY_HOME" demo
fi
exec nf --workspace "$NEURALFOUNDRY_HOME" "$@"
