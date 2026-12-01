#!/bin/sh
# Regenerates the test CA and the localhost server certificate used by p21_openai and p22_llama_cpp.
# macOS refuses any TLS server certificate valid for more than 825 days, even under a custom root
# (errSecCertificateNotStandardsCompliant, -67901): rerun this script before server.pem expires.
set -eu
cd "$(dirname "$0")"
# Relative, so a native Windows openssl under Git Bash (MSYS_NO_PATHCONV=1) can open it too.
tmp=$(mktemp -d ./tmp.XXXXXX)
trap 'rm -rf "$tmp"' EXIT

openssl req -x509 -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -sha256 \
    -keyout "$tmp/ca.key" -out ca.pem -days 36500 -subj "/CN=weight-surgeon test CA" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign"

openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -sha256 \
    -keyout server.key -out "$tmp/server.csr" -subj "/CN=localhost"

cat > "$tmp/server.ext" <<EOF
basicConstraints=CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=serverAuth
subjectAltName=DNS:localhost,IP:127.0.0.1
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid
EOF

openssl x509 -req -in "$tmp/server.csr" -CA ca.pem -CAkey "$tmp/ca.key" \
    -out server.pem -days 825 -sha256 -extfile "$tmp/server.ext"
