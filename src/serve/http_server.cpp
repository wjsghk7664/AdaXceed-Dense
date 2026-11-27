#include "serve/http_server.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <string_view>
#include <thread>

#include <httplib/httplib.h>

#include "core/error.h"
#include "serve/ollama.h"
#include "serve/openai.h"

namespace vx::serve {

bool is_loopback(const std::string& host) {
  std::string h;
  h.reserve(host.size());
  for (unsigned char ch : host) h.push_back(static_cast<char>(std::tolower(ch)));
  if (h == "localhost" || h == "::1" || h == "[::1]") return true;
  if (h.rfind("127.", 0) == 0) {
    int dots = 0, cur = -1;
    for (size_t i = 4; i < h.size(); ++i) {
      const char ch = h[i];
      if (ch == '.') {
        if (cur < 0 || cur > 255 || ++dots > 2) return false;
        cur = -1;
      } else if (ch >= '0' && ch <= '9') {
        cur = (cur < 0 ? 0 : cur * 10) + (ch - '0');
        if (cur > 255) return false;
      } else {
        return false;
      }
    }
    return dots == 2 && cur >= 0 && cur <= 255;
  }
  return false;
}

namespace {
std::string strip_host_port(std::string h) {
  if (!h.empty() && h.front() == '[') {
    const size_t rb = h.find(']');
    return rb != std::string::npos ? h.substr(0, rb + 1) : h;
  }
  const size_t colon = h.rfind(':');
  if (colon != std::string::npos && h.find(':') == colon) return h.substr(0, colon);
  return h;
}
// constant-time comparison of the presented key
bool same_key(const std::string& a, const std::string& b) {
  unsigned d = static_cast<unsigned>(a.size() ^ b.size());
  for (size_t i = 0; i < a.size(); ++i) d |= static_cast<unsigned>(static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b.empty() ? 0 : b[i % b.size()]));
  return d == 0;
}
}  // namespace

struct HttpServer::Impl {
  Api& api;
  HttpConfig c;
  httplib::Server svr;
  std::thread th;
  int bound = 0;
  std::mutex log_mu;
  std::ofstream log;

  Impl(Api& a, const HttpConfig& cfg) : api(a), c(cfg) {}

  void access(const httplib::Request& req, int status, double ms) {
    if (!log.is_open()) return;
    std::lock_guard lk(log_mu);
    log << std::format("{} {} {} {} {:.1f}ms\n", std::chrono::system_clock::now().time_since_epoch().count(), req.remote_addr, req.method + " " + req.path,
                       status, ms);
    log.flush();
  }

  static void reply(httplib::Response& res, const HttpReply& r) {
    res.status = r.status;
    res.set_content(r.body, r.content_type);
  }

  // A streaming reply: SSE events pulled from the request's queue on this connection's thread. A failed write = the
  // client is gone: the queue is marked and the scheduler cancels the request at the next window boundary.
  static void stream(httplib::Response& res, const Api::Result& r) {
    auto q = r.stream;
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-VX-Request", std::to_string(r.request));
    res.set_chunked_content_provider(
        "text/event-stream",
        [q](size_t, httplib::DataSink& sink) {
          for (;;) {
            std::string ev;
            bool timed_out = false;
            if (q->pop(ev, 1000, timed_out)) {
              const std::string line = "data: " + ev + "\n\n";
              if (!sink.write(line.data(), line.size())) {
                q->client_gone();
                return false;
              }
              if (ev == "[DONE]") {
                sink.done();
                return true;
              }
              continue;
            }
            if (!timed_out) {  // closed without [DONE] (cancelled)
              sink.done();
              return true;
            }
            if (sink.is_writable && !sink.is_writable()) {
              q->client_gone();
              return false;
            }
            static const std::string ping = ": ping\n\n";  // SSE comment keeps proxies and idle checks quiet
            if (!sink.write(ping.data(), ping.size())) {
              q->client_gone();
              return false;
            }
          }
        },
        [q](bool success) {
          if (!success) q->client_gone();
        });
  }

  // Ollama's streaming form: one JSON object per line (application/x-ndjson), converted from the OpenAI events
  static void stream_lines(httplib::Response& res, const OllamaResult& o) {
    auto q = o.stream;
    auto conv = o.line;
    res.status = 200;
    res.set_chunked_content_provider(
        "application/x-ndjson",
        [q, conv](size_t, httplib::DataSink& sink) {
          for (;;) {
            std::string ev;
            bool timed_out = false;
            if (q->pop(ev, 1000, timed_out)) {
              if (ev == "[DONE]") {
                sink.done();
                return true;
              }
              const std::string l = conv(ev);
              if (l.empty()) continue;
              const std::string line = l + "\n";
              if (!sink.write(line.data(), line.size())) {
                q->client_gone();
                return false;
              }
              continue;
            }
            if (!timed_out) {
              sink.done();
              return true;
            }
            if (sink.is_writable && !sink.is_writable()) {
              q->client_gone();
              return false;
            }
          }
        },
        [q](bool success) {
          if (!success) q->client_gone();
        });
  }

  void routes() {
    svr.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
      if (!c.cors_allow_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", c.cors_allow_origin);
        res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        if (req.method == "OPTIONS") {
          res.status = 204;
          return httplib::Server::HandlerResponse::Handled;
        }
      }
      if (req.path == "/health") return httplib::Server::HandlerResponse::Unhandled;
      // Localhost DNS-rebinding & Browser CSRF guards: when bound to loopback without an API key,
      // reject forged Host headers and cross-origin browser requests unless --cors-allow-origin is configured.
      if (c.api_key.empty() && is_loopback(c.host)) {
        const std::string host_hdr = strip_host_port(req.get_header_value("Host"));
        if (!host_hdr.empty() && !is_loopback(host_hdr)) {
          res.status = 403;
          res.set_content(R"json({"error":{"message":"forbidden Host header on unauthenticated loopback listener (DNS rebinding guard); pass --host <addr> and --api-key <key> when serving via Docker or a reverse proxy","type":"invalid_request_error","param":null,"code":"forbidden_host"}})json",
                          "application/json");
          access(req, 403, 0);
          return httplib::Server::HandlerResponse::Handled;
        }
        const std::string origin_hdr = req.get_header_value("Origin");
        if (!origin_hdr.empty() && (c.cors_allow_origin.empty() || (c.cors_allow_origin != "*" && c.cors_allow_origin != origin_hdr))) {
          res.status = 403;
          res.set_content(R"json({"error":{"message":"cross-origin browser request blocked on unauthenticated localhost; pass --cors-allow-origin <origin> or --api-key <key> (with --host 0.0.0.0 if listening beyond loopback)","type":"invalid_request_error","param":null,"code":"forbidden_origin"}})json",
                          "application/json");
          access(req, 403, 0);
          return httplib::Server::HandlerResponse::Handled;
        }
        const bool has_post_body = !req.body.empty() ||
                                   (req.has_header("Content-Length") && req.get_header_value("Content-Length") != "0") ||
                                   req.has_header("Transfer-Encoding");
        if (req.method == "POST" && has_post_body) {
          std::string ct = req.get_header_value("Content-Type");
          std::transform(ct.begin(), ct.end(), ct.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
          if (!ct.empty() && ct.find("application/json") == std::string::npos) {
            res.status = 415;
            res.set_content(R"json({"error":{"message":"Content-Type must be application/json on POST endpoints","type":"invalid_request_error","param":null,"code":"unsupported_media_type"}})json",
                            "application/json");
            access(req, 415, 0);
            return httplib::Server::HandlerResponse::Handled;
          }
        }
      }
      if (!c.api_key.empty()) {
        const std::string h = req.get_header_value("Authorization");
        const std::string want = "Bearer " + c.api_key;
        if (!same_key(h, want)) {
          res.status = 401;
          res.set_content(R"({"error":{"message":"invalid or missing API key","type":"invalid_request_error","param":null,"code":"invalid_api_key"}})",
                          "application/json");
          access(req, 401, 0);
          return httplib::Server::HandlerResponse::Handled;
        }
      }
      return httplib::Server::HandlerResponse::Unhandled;
    });
    auto post_gen = [this](bool chat) {
      return [this, chat](const httplib::Request& req, httplib::Response& res) {
        const auto t0 = std::chrono::steady_clock::now();
        auto is_closed = [&req]() { return req.is_connection_closed(); };
        Api::Result r = chat ? api.chat(req.body, is_closed) : api.completions(req.body, is_closed);
        if (r.stream) stream(res, r);
        else reply(res, r.reply);
        access(req, res.status, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      };
    };
    svr.Post("/v1/chat/completions", post_gen(true));
    svr.Post("/v1/completions", post_gen(false));
    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.models()); });
    svr.Get("/v1/status", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.status()); });
    svr.Get("/health", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.health()); });
    svr.Post("/v1/cancel", [this](const httplib::Request& req, httplib::Response& res) { reply(res, api.cancel(req.body)); });
    svr.Post("/v1/sleep", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.sleep_wake(true)); });
    svr.Post("/v1/wake", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.sleep_wake(false)); });
    auto ollama = [this](bool chat) {
      return [this, chat](const httplib::Request& req, httplib::Response& res) {
        const auto t0 = std::chrono::steady_clock::now();
        auto is_closed = [&req]() { return req.is_connection_closed(); };
        OllamaResult o = chat ? ollama_chat(api, req.body, api.model_id(), is_closed)
                              : ollama_generate(api, req.body, api.model_id(), is_closed);
        if (o.stream) stream_lines(res, o);
        else reply(res, o.reply);
        access(req, res.status, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      };
    };
    svr.Post("/api/chat", ollama(true));
    svr.Post("/api/generate", ollama(false));
    svr.Get("/api/tags", [this](const httplib::Request&, httplib::Response& res) { reply(res, ollama_tags(api.model_id())); });
    svr.Get("/api/version", [](const httplib::Request&, httplib::Response& res) { reply(res, ollama_version()); });
    svr.Post("/api/show", [this](const httplib::Request&, httplib::Response& res) { reply(res, ollama_show(api.model_id())); });
    svr.Post("/tokenize", [this](const httplib::Request& req, httplib::Response& res) { reply(res, api.tokenize(req.body)); });
    svr.Post("/detokenize", [this](const httplib::Request& req, httplib::Response& res) { reply(res, api.detokenize(req.body)); });
    svr.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
      std::string msg = "internal error";
      try {
        if (ep) std::rethrow_exception(ep);
      } catch (const std::exception& e) {
        msg = e.what();
      } catch (...) {
      }
      res.status = 500;
      std::string esc;
      for (char ch : msg) {
        if (ch == '"') esc += "\\\"";
        else if (ch == '\\') esc += "\\\\";
        else if (ch == '\n') esc += "\\n";
        else if (ch == '\r') esc += "\\r";
        else if (static_cast<unsigned char>(ch) >= 0x20) esc += ch;
      }
      res.set_content(std::format(R"({{"error":{{"message":"{}","type":"server_error","param":null,"code":null}}}})", esc), "application/json");
    });
  }
};

HttpServer::HttpServer(Api& api, const HttpConfig& c) : impl_(std::make_unique<Impl>(api, c)) {}
HttpServer::~HttpServer() { stop(); }

void HttpServer::start() {
  Impl& m = *impl_;
  if (!is_loopback(m.c.host) && m.c.api_key.empty())
    fail("refusing to listen on {} without an API key (--api-key or VX_API_KEY): only localhost is open by default", m.c.host);
  if (!m.c.access_log.empty()) {
    const std::filesystem::path log_path(
        std::u8string_view(reinterpret_cast<const char8_t*>(m.c.access_log.data()), m.c.access_log.size()));
    m.log.open(log_path, std::ios::app);
  }
  const int threads = std::max(4, m.c.threads);
  m.svr.new_task_queue = [threads] { return new httplib::ThreadPool(static_cast<size_t>(threads)); };
  m.svr.set_read_timeout(600);
  m.svr.set_write_timeout(600);
  m.svr.set_payload_max_length(64ull << 20);
  m.routes();
  if (m.c.port == 0) {
    m.bound = m.svr.bind_to_any_port(m.c.host);
    if (m.bound <= 0) fail("cannot bind {}", m.c.host);
  } else {
    if (!m.svr.bind_to_port(m.c.host, m.c.port)) fail("cannot bind {}:{} (in use?)", m.c.host, m.c.port);
    m.bound = m.c.port;
  }
  m.th = std::thread([&m] { m.svr.listen_after_bind(); });
  m.svr.wait_until_ready();
}

void HttpServer::stop() {
  if (!impl_) return;
  if (impl_->svr.is_running()) impl_->svr.stop();
  if (impl_->th.joinable()) impl_->th.join();
}

int HttpServer::port() const { return impl_->bound; }

void HttpServer::wait() {
  if (impl_->th.joinable()) impl_->th.join();
}

}  // namespace vx::serve
