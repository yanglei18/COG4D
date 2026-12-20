#!/usr/bin/env bash
# Compatibility entry point for existing Multi-Object runs.
exec bash "$(dirname "$0")/run_multi_object.sh" "$@"
