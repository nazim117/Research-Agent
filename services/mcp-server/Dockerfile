FROM golang:1.26-alpine AS builder

WORKDIR /app

COPY . .

RUN go mod tidy

RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 \
    go build -ldflags="-s -w" -o app ./cmd/server

FROM gcr.io/distroless/static:nonroot

WORKDIR /app

COPY --from=builder /app/app /app/app

EXPOSE 8083

ENTRYPOINT ["/app/app"]
