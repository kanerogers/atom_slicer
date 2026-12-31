export default {
  async fetch(request, env) {
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response(
        JSON.stringify({
          ok: false,
          error: "read-only public feed: printer controls are LAN-only",
        }),
        {
          status: 403,
          headers: { "content-type": "application/json; charset=utf-8" },
        },
      );
    }

    const incoming = new URL(request.url);
    const target = new URL(
      incoming.pathname + incoming.search,
      "http://127.0.0.1:7843",
    );

    const headers = new Headers();
    for (const name of [
      "accept",
      "accept-encoding",
      "if-none-match",
      "if-modified-since",
      "last-event-id",
    ]) {
      const value = request.headers.get(name);
      if (value) headers.set(name, value);
    }

    try {
      return await env.ATOM_SLICER.fetch(target.toString(), {
        method: request.method,
        headers,
      });
    } catch (err) {
      return new Response(
        `ATOM Slicer upstream unreachable (${err?.message || err})`,
        {
          status: 502,
          headers: { "content-type": "text/plain; charset=utf-8" },
        },
      );
    }
  },
};
