import { NextRequest, NextResponse } from "next/server";
import { getIndex, getReferenceGraph } from "@/lib/getRelatedPosts";
import {
  getPrecomputedGraph,
  type PrecomputedGraph,
} from "@/lib/blogGraphIndex";
import {
  buildEgoGraph,
  buildUniverseGraph,
  type GraphResponse,
} from "@/lib/blogGraph";

// Re-export the graph payload types so existing importers keep a stable path.
export type {
  GraphNode,
  GraphEdge,
  GraphResponse,
} from "@/lib/blogGraph";

// ─────────────── Route handler ───────────────
//
// This route is the runtime FALLBACK for the graph. In production the article
// page inlines a precomputed ego graph (scripts/buildRelatedGraph.ts →
// getPrecomputedGraph), so the client never has to hit this endpoint on a normal
// article view. It still serves universe mode, and dev, where nothing is
// precomputed.
//
// Production must never call getIndex(): its O(N²) adjacency needs several GB,
// so one request here used to crash the whole server with heap out of memory.

/** Precomputed graphs store edges as node indices; the API speaks slugs. */
function expand(g: PrecomputedGraph): GraphResponse {
  return {
    mode: g.mode,
    currentNodeId: g.nodes[g.centre]?.slug,
    palette: g.palette,
    nodes: g.nodes.map((n) => ({ ...n, id: n.slug, publishDate: "" })),
    edges: g.edges.map((e) => ({
      ...e,
      source: g.nodes[e.source]?.slug ?? "",
      target: g.nodes[e.target]?.slug ?? "",
    })),
  };
}

export async function GET(request: NextRequest) {
  try {
    const { searchParams } = new URL(request.url);
    const slug = searchParams.get("slug")?.trim();
    const precomputed = slug ? getPrecomputedGraph(slug) : null;

    let payload: GraphResponse;
    if (precomputed) {
      payload = expand(precomputed);
    } else if (slug && process.env.NODE_ENV !== "production") {
      const idx = await getIndex();
      payload = buildEgoGraph(slug, idx) ?? buildUniverseGraph(idx);
    } else {
      payload = buildUniverseGraph(await getReferenceGraph());
    }

    return NextResponse.json(payload, {
      headers: {
        "Cache-Control":
          "public, s-maxage=3600, stale-while-revalidate=86400",
      },
    });
  } catch (err) {
    console.error("Error building graph:", err);
    return NextResponse.json(
      { mode: "ego", nodes: [], edges: [], palette: {} },
      { status: 500 },
    );
  }
}
