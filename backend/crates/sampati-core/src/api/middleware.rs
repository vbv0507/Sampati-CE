use std::io::Write;

use axum::body::{Body, to_bytes};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue, Method, Request, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::json;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::api::auth::{DEMO_COOKIE_NAME, extract_bearer_or_cookie, forwarded_headers_trusted};
use crate::api::{
    ARCHIVE_BODY_LIMIT_BYTES, AppState, JSON_BODY_LIMIT_BYTES, UPLOAD_BODY_SLACK_BYTES,
};

fn extract_origin_from_headers(headers: &axum::http::HeaderMap) -> Option<String> {
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        return Some(origin.trim().trim_end_matches('/').to_string());
    }
    if let Some(referer) = headers.get(header::REFERER).and_then(|v| v.to_str().ok())
        && let Ok(parsed) = reqwest::Url::parse(referer)
    {
        let scheme = parsed.scheme();
        if let Some(host) = parsed.host_str() {
            let port_part = parsed.port().map(|p| format!(":{p}")).unwrap_or_default();
            return Some(format!("{scheme}://{host}{port_part}"));
        }
    }
    None
}

fn metric_method(method: &Method) -> &'static str {
    match *method {
        Method::GET => "GET",
        Method::HEAD => "HEAD",
        Method::POST => "POST",
        Method::PUT => "PUT",
        Method::PATCH => "PATCH",
        Method::DELETE => "DELETE",
        Method::OPTIONS => "OPTIONS",
        Method::CONNECT => "CONNECT",
        Method::TRACE => "TRACE",
        _ => "OTHER",
    }
}

/// Dashboard list/overview GETs whose JSON may be compressed and
/// revalidated with an ETag. Everything else under /v1/ stays no-store:
/// auth, secrets and downloads are never cached or compressed here.
fn is_cacheable_list_get(method: &Method, path: &str) -> bool {
    method == Method::GET
        && matches!(
            path,
            "/v1/findings"
                | "/v1/controls"
                | "/v1/controls/summary"
                | "/v1/evidence"
                | "/v1/evidence/manual"
                | "/v1/overview"
                | "/v1/frameworks"
        )
}

const COMPRESS_MIN_BYTES: usize = 1024;
const COMPRESS_MAX_BYTES: usize = 32 * 1024 * 1024;

fn accepts_gzip(headers: &axum::http::HeaderMap) -> bool {
    headers
        .get(header::ACCEPT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.split(',').any(|part| {
                let mut pieces = part.trim().split(';');
                let coding = pieces.next().unwrap_or("").trim();
                // Honour an explicit q=0 refusal.
                let refused = pieces.any(|p| {
                    let p = p.trim();
                    p == "q=0" || p == "q=0.0" || p == "q=0.00" || p == "q=0.000"
                });
                (coding.eq_ignore_ascii_case("gzip") || coding == "*") && !refused
            })
        })
}

/// Add ETag revalidation and gzip compression to a cacheable JSON list
/// response. The ETag is over the uncompressed body, so it is stable
/// whether or not the client accepts gzip. `private, no-cache` means a
/// browser may store the body but must revalidate before reuse, so a
/// mutation is never hidden by a stale copy: the handler (and its auth
/// check) runs first, and only an unchanged body earns a 304.
async fn compress_and_revalidate(
    response: Response,
    if_none_match: Option<&str>,
    gzip_ok: bool,
) -> Response {
    if response.status() != StatusCode::OK
        || response.headers().contains_key(header::CONTENT_ENCODING)
        || !response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("application/json"))
    {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let Ok(bytes) = to_bytes(body, COMPRESS_MAX_BYTES).await else {
        // Too large to buffer safely; serve it untouched is no longer
        // possible once consumed, so fail closed with a plain 500.
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(json!({ "detail": "Response too large" })),
        )
            .into_response();
    };
    let etag = format!("W/\"{}\"", hex::encode(Sha256::digest(&bytes)));
    parts.headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-cache"),
    );
    parts.headers.insert(
        header::VARY,
        HeaderValue::from_static("Accept-Encoding, Authorization, Cookie, X-Sampati-Workspace"),
    );
    if let Ok(v) = HeaderValue::from_str(&etag) {
        parts.headers.insert(header::ETAG, v);
    }
    let fresh = if_none_match.is_some_and(|v| {
        v.split(',').any(|candidate| {
            let candidate = candidate.trim();
            candidate == "*" || candidate == etag || candidate == etag.trim_start_matches("W/")
        })
    });
    if fresh {
        parts.status = StatusCode::NOT_MODIFIED;
        parts.headers.remove(header::CONTENT_TYPE);
        parts.headers.remove(header::CONTENT_LENGTH);
        return Response::from_parts(parts, Body::empty());
    }
    if gzip_ok && bytes.len() >= COMPRESS_MIN_BYTES {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
        if encoder.write_all(&bytes).is_ok()
            && let Ok(compressed) = encoder.finish()
            && compressed.len() < bytes.len()
        {
            parts
                .headers
                .insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
            parts.headers.remove(header::CONTENT_LENGTH);
            return Response::from_parts(parts, Body::from(compressed));
        }
    }
    Response::from_parts(parts, Body::from(bytes))
}

fn is_allowed_origin(
    origin: &str,
    allowed: &[String],
    headers: &axum::http::HeaderMap,
    trust_forwarded_host: bool,
) -> bool {
    // Explicit allowlist. A "*" entry is deliberately NOT honoured:
    // reflecting any origin together with
    // `Access-Control-Allow-Credentials: true` would let any website make
    // credentialed requests. Operators list each extra dashboard origin
    // in SAMPATI_CORS_ORIGINS (comma-separated).
    let norm = origin.trim().trim_end_matches('/');
    if allowed
        .iter()
        .any(|cfg| cfg.trim().trim_end_matches('/') == norm)
    {
        return true;
    }
    // Same-host default for domain deployments: when the dashboard is
    // served from the same host the browser is talking to (the normal
    // reverse-proxy setup), its origin is allowed without the operator
    // having to restate the domain in SAMPATI_CORS_ORIGINS. The public
    // host arrives as X-Forwarded-Host from the dashboard proxy, or as
    // Host on a direct deployment. A cross-site attacker page cannot
    // forge either header in a browser: setting them needs a preflight,
    // and that preflight is itself checked against this rule.
    // X-Forwarded-Host is only believed from the trusted dashboard
    // proxy; anyone else gets compared against the Host header the
    // browser itself set, which a cross-site page cannot forge.
    let public_host = (if trust_forwarded_host {
        headers.get("x-forwarded-host")
    } else {
        None
    })
    .and_then(|v| v.to_str().ok())
    .and_then(|v| v.split(',').next())
    .map(str::trim)
    .filter(|v| !v.is_empty())
    .or_else(|| headers.get(header::HOST).and_then(|v| v.to_str().ok()))
    .map(|v| v.trim().to_ascii_lowercase());
    let Some(public_host) = public_host else {
        return false;
    };
    let Ok(parsed) = reqwest::Url::parse(norm) else {
        return false;
    };
    let Some(origin_host) = parsed.host_str() else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    // Compare host and effective port, treating an omitted port as
    // the scheme default on both sides (https://example.com and a
    // forwarded host of example.com:443 are the same origin host).
    let default_port = if parsed.scheme() == "https" { 443 } else { 80 };
    let origin_port = parsed.port().unwrap_or(default_port);
    let (public_name, public_port) = match public_host.rsplit_once(':') {
        Some((name, port)) if port.chars().all(|c| c.is_ascii_digit()) && !name.is_empty() => (
            name.to_string(),
            port.parse::<u16>().unwrap_or(default_port),
        ),
        _ => (public_host.clone(), default_port),
    };
    origin_host.eq_ignore_ascii_case(public_name.trim_matches(|c| c == '[' || c == ']'))
        && origin_port == public_port
}

/// True when the request reached us over HTTPS, either directly
/// behind a TLS-terminating proxy that says so, or because the
/// operator turned HSTS on explicitly.
fn request_is_https(state: &AppState, headers: &axum::http::HeaderMap) -> bool {
    if state.settings.enable_hsts {
        return true;
    }
    headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(',').next())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("https"))
}

/// Browser security headers for every response this API sends,
/// including errors and CORS preflights. The API serves JSON and
/// downloads, never HTML, so the content security policy can deny
/// everything: a response that somehow lands in a browser as a
/// document gets no scripts, no framing and no form posts.
fn add_security_headers(
    headers: &mut axum::http::HeaderMap,
    state: &AppState,
    req_headers: &axum::http::HeaderMap,
) {
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(
            "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        ),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("strict-origin-when-cross-origin"),
    );
    headers.insert(
        HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("geolocation=(), microphone=(), camera=()"),
    );
    headers.insert(
        HeaderName::from_static("cross-origin-opener-policy"),
        HeaderValue::from_static("same-origin"),
    );
    if request_is_https(state, req_headers) {
        headers.insert(
            header::STRICT_TRANSPORT_SECURITY,
            HeaderValue::from_static("max-age=31536000; includeSubDomains"),
        );
    }
}

pub async fn security_and_cors_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let req_headers = req.headers().clone();
    let peer_ip = req
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|info| info.0.ip());
    let trust_forwarded = forwarded_headers_trusted(&state.settings, peer_ip, &req_headers);
    let req_origin = extract_origin_from_headers(&req_headers);
    let has_cors_origin = req_origin.as_deref().is_some_and(|o| {
        is_allowed_origin(
            o,
            &state.settings.cors_origins,
            &req_headers,
            trust_forwarded,
        )
    });

    // CORS preflight: an OPTIONS carrying both Origin and
    // Access-Control-Request-Method. A plain OPTIONS is not a
    // preflight and falls through to the router. The allowed-headers
    // list must name every custom header the dashboard sends,
    // including X-Bootstrap-Token, or first-run setup from a
    // cross-origin dashboard fails its preflight before it starts.
    let is_preflight = method == Method::OPTIONS
        && req_headers.contains_key(header::ORIGIN)
        && req_headers.contains_key(header::ACCESS_CONTROL_REQUEST_METHOD);
    if is_preflight {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        add_security_headers(resp.headers_mut(), &state, &req_headers);
        resp.headers_mut().insert(
            header::VARY,
            HeaderValue::from_static(
                "Origin, Access-Control-Request-Method, Access-Control-Request-Headers",
            ),
        );
        if has_cors_origin
            && let Some(ref origin) = req_origin
            && let Ok(ov) = HeaderValue::from_str(origin)
        {
            resp.headers_mut()
                .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, ov);
            resp.headers_mut().insert(
                header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
                HeaderValue::from_static("true"),
            );
            resp.headers_mut().insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, PUT, PATCH, DELETE, OPTIONS"),
            );
            resp.headers_mut().insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static(
                    "Authorization, Content-Type, X-Request-ID, X-Sampati-Workspace, X-Sampati-Api-Key, X-Bootstrap-Token",
                ),
            );
            resp.headers_mut().insert(
                header::ACCESS_CONTROL_MAX_AGE,
                HeaderValue::from_static("600"),
            );
        }
        return resp;
    }

    // CSRF origin check on unsafe requests. Two cases must carry an
    // allowed Origin/Referer:
    //  - cookie-authenticated requests (primary or demo session
    //    cookie): the classic cross-site form/fetch attack rides the
    //    cookie the browser attaches automatically;
    //  - requests with no Authorization or API key at all, which
    //    covers login and bootstrap: a cross-site page must not be
    //    able to sign a victim in as the attacker (login CSRF) or
    //    drive first-run setup.
    // Bearer/API-key requests are exempt: a cross-site page cannot
    // attach those headers without a preflight this middleware
    // already refuses for unlisted origins. Non-browser clients send
    // no Origin and are unaffected in the second case only when they
    // also send credentials; a bare unsafe request with a foreign
    // Origin is refused.
    let is_unsafe = matches!(
        method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    );
    if is_unsafe && state.settings.enforce_csrf_origin {
        let (tok, from_cookie) =
            extract_bearer_or_cookie(&req_headers, &state.settings.auth_cookie_name);
        let (demo_tok, demo_from_cookie) = extract_bearer_or_cookie(&req_headers, DEMO_COOKIE_NAME);
        let cookie_auth =
            (tok.is_some() && from_cookie) || (demo_tok.is_some() && demo_from_cookie);
        let has_header_credentials = req_headers.contains_key(header::AUTHORIZATION)
            || req_headers.contains_key("x-sampati-api-key");
        let needs_origin_check = cookie_auth || !has_header_credentials;
        if needs_origin_check {
            let valid = req_origin.as_deref().is_some_and(|o| {
                is_allowed_origin(
                    o,
                    &state.settings.cors_origins,
                    &req_headers,
                    trust_forwarded,
                )
            });
            // No Origin at all: cookie-authenticated browser requests
            // always carry one on unsafe methods, so its absence means
            // a non-browser client (or a stripped header). Refuse the
            // cookie case, allow the credential-less case (scripts
            // calling login/bootstrap directly).
            let refused = if req_origin.is_some() {
                !valid
            } else {
                cookie_auth
            };
            if refused {
                let mut resp = (
                    StatusCode::FORBIDDEN,
                    axum::Json(json!({ "detail": "CSRF origin validation failed" })),
                )
                    .into_response();
                add_security_headers(resp.headers_mut(), &state, &req_headers);
                return resp;
            }
        }
    }

    if let Err((status, detail)) = state.extensions.on_request(&req_headers, &method, &path) {
        let mut resp = (status, axum::Json(json!({ "detail": detail }))).into_response();
        add_security_headers(resp.headers_mut(), &state, &req_headers);
        return resp;
    }

    let request_id = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.trim().is_empty() && s.len() <= 128)
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    let cacheable = is_cacheable_list_get(&method, &path);
    let gzip_ok = accepts_gzip(req.headers());
    let if_none_match = req
        .headers()
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let mut response = next.run(req).await;
    if cacheable {
        response = compress_and_revalidate(response, if_none_match.as_deref(), gzip_ok).await;
    }
    let status_str = response.status().as_u16().to_string();
    state.metrics.inc(
        "sampati_http_requests_total",
        &[("method", metric_method(&method)), ("status", &status_str)],
    );

    let revalidatable =
        cacheable && matches!(response.status(), StatusCode::OK | StatusCode::NOT_MODIFIED);
    add_security_headers(response.headers_mut(), &state, &req_headers);
    let headers = response.headers_mut();
    if let Ok(val) = HeaderValue::from_str(&request_id) {
        headers.insert(HeaderName::from_static("x-request-id"), val);
    }
    if path.starts_with("/v1/") && !revalidatable {
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }

    if has_cors_origin
        && let Some(ref origin) = req_origin
        && let Ok(ov) = HeaderValue::from_str(origin)
    {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, ov);
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
            HeaderValue::from_static("true"),
        );
        // Append to any Vary the compression layer already set.
        let vary = match headers.get(header::VARY).and_then(|v| v.to_str().ok()) {
            Some(existing) if !existing.contains("Origin") => format!("{existing}, Origin"),
            Some(existing) => existing.to_string(),
            None => "Origin".to_string(),
        };
        if let Ok(value) = HeaderValue::from_str(&vary) {
            headers.insert(header::VARY, value);
        }
        headers.insert(
            header::ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static(
                "X-Sampati-Checksum-SHA256, X-Request-ID, X-Total-Count, X-Limit, X-Offset, X-Total-Pages, ETag",
            ),
        );
    }

    response
}

/// Per-route-class request body limit, enforced from `Content-Length`
/// before routing so it also covers handlers that never read a body
/// (demo start/reset, sync, collect). Chunked bodies without a length are
/// still bounded by the `DefaultBodyLimit` layers on each route class for
/// every handler that extracts a body.
pub async fn body_limit_middleware(
    State(state): State<AppState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let limit = match request.uri().path() {
        "/v1/plugins/install" => ARCHIVE_BODY_LIMIT_BYTES,
        "/v1/plugins/install-yaml" | "/v1/evidence/manual/upload" => {
            state.settings.max_upload_bytes + UPLOAD_BODY_SLACK_BYTES
        }
        _ => JSON_BODY_LIMIT_BYTES,
    };
    let declared = request
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<usize>().ok());
    if let Some(len) = declared
        && len > limit
    {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            axum::Json(json!({
                "detail": format!(
                    "Request body of {len} bytes exceeds the {limit} byte limit for this route"
                )
            })),
        )
            .into_response();
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::{Method, metric_method};

    #[test]
    fn custom_methods_share_one_metric_label() {
        assert_eq!(metric_method(&Method::GET), "GET");
        assert_eq!(metric_method(&Method::POST), "POST");

        for name in ["CUSTOM-A", "CUSTOM-B", "get"] {
            let method = Method::from_bytes(name.as_bytes()).unwrap();
            assert_eq!(metric_method(&method), "OTHER");
        }
    }
}
