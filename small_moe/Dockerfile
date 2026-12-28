# Debian, not Alpine: Google's engine needs glibc.
FROM ghcr.io/home-assistant/base-debian:trixie-2026.11.1 AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc make libc6-dev unzip
COPY engine /build
RUN make -C /build
# Google's engine, the package litert-lm-api from PyPI (Apache 2.0), checked and unpacked
RUN curl -fsSL --retry 3 -o /tmp/litert.whl https://files.pythonhosted.org/packages/02/ed/fcc1b32cbfb9b87378b2347ce5264960ff3317fdb6a3ef3822bb55c41d34/litert_lm_api-0.21.0-py3-none-manylinux_2_27_aarch64.whl \
    && echo "6d8a4fae92bbdd2cbb6dfcd9134201c4f1db1fda20e6b370babbae66637f612e  /tmp/litert.whl" | sha256sum -c - \
    && unzip -q /tmp/litert.whl -d /usr/local/lib/litert

FROM ghcr.io/home-assistant/base-debian:trixie-2026.11.1
RUN apt-get update && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/sme /build/pibench /usr/local/bin/
COPY --from=build /usr/local/lib/litert /usr/local/lib/litert
COPY app /app
COPY run.sh /run.sh
RUN chmod a+x /run.sh
CMD ["/run.sh"]
