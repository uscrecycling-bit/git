# Crypto recording is disabled. This wrapper never starts crypto_recorder.py.
# Leftover SQRCCrypto services exit cleanly. Does not delete recorded crypto data.
param([string]$Home2 = $(if ($env:SQRC_HOME) { $env:SQRC_HOME } else { "$env:USERPROFILE\sqrc" }))
exit 0
