FROM ghcr.io/home-assistant/base:3.24 AS build
RUN apk add --no-cache build-base linux-headers
COPY engine /build
RUN make -C /build

FROM ghcr.io/home-assistant/base:3.24
RUN apk add --no-cache python3
COPY --from=build /build/sme /build/pibench /usr/local/bin/
COPY app /app
COPY run.sh /run.sh
RUN chmod a+x /run.sh
CMD ["/run.sh"]
