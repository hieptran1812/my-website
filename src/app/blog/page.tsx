"use client";

import React, { useState, useEffect } from "react";
import Image from "next/image";
import FadeInWrapper from "@/components/FadeInWrapper";
import ReadBadge from "@/components/read/ReadBadge";
import SaveButton from "@/components/read/SaveButton";
import ReadingPanel from "@/components/read/ReadingPanel";
import ReadFilterChips from "@/components/read/ReadFilterChips";
import { useStatusListing } from "@/components/hooks/useStatusListing";
import CategoryHero from "@/components/CategoryHero";
import ArticleCard from "@/components/ArticleCard";
import ArticleGrid from "@/components/ArticleGrid";
import { formatDateMedium, formatDateShort } from "@/lib/dateUtils";
import {
  getArticleImageUrl,
  getCardImageProps,
  BLUR_DATA_URL,
} from "@/lib/articleImage";
import { categoryLabel } from "@/lib/categoryLabels";

interface BlogPostMetadata {
  slug: string;
  title: string;
  publishDate: string;
  readTime: string;
  category: string;
  author: string;
  tags: string[];
  image: string;
  excerpt: string;
}

interface PostsResponse {
  posts: BlogPostMetadata[];
  pagination?: {
    page: number;
    limit: number;
    total: number;
    totalPages: number;
    hasMore: boolean;
  };
  categoryCounts?: Record<string, number>;
}

interface Article {
  title: string;
  summary: string;
  image: string;
  date: string;
  link: string;
  category: string;
  readTime: string;
  tags: string[];
}

// Convert BlogPostMetadata to Article format
function convertToArticle(post: BlogPostMetadata): Article {
  return {
    title: post.title,
    summary: post.excerpt,
    image: post.image,
    date: post.publishDate,
    link: `/blog/${post.slug}`, // This now includes the full category/post-name format
    category: post.category,
    readTime: post.readTime,
    tags: post.tags || [],
  };
}

// Convert local Article to lib Article format
function convertToLibArticle(
  article: Article,
  originalSlug?: string,
): import("@/lib/blog").Article {
  return {
    id: originalSlug || article.link.split("/").pop() || "unknown",
    title: article.title,
    excerpt: article.summary,
    content: "",
    image: getArticleImageUrl(article),
    category: article.category,
    subcategory: article.category,
    date: article.date,
    readTime: article.readTime,
    tags: article.tags || [],
    difficulty: "Intermediate" as const,
    slug: originalSlug || article.link.split("/").pop() || "unknown",
    featured: false,
  };
}

export default function BlogPage() {
  const [articles, setArticles] = useState<Article[]>([]);
  const [categoryCounts, setCategoryCounts] = useState<Record<string, number>>(
    {},
  );
  const [isLoading, setIsLoading] = useState(true);
  const [page, setPage] = useState(1);
  const [hasMore, setHasMore] = useState(false);
  const [remainingCount, setRemainingCount] = useState(0);
  const [loadingMore, setLoadingMore] = useState(false);

  // Items per page (server-side pagination)
  const ITEMS_PER_PAGE = 9;
  const filter = useStatusListing<BlogPostMetadata>(ITEMS_PER_PAGE);

  useEffect(() => {
    async function fetchInitial() {
      try {
        const response = await fetch(
          `/api/blog/posts/?page=1&limit=${ITEMS_PER_PAGE}`,
        );
        const data: PostsResponse = await response.json();
        const posts = data.posts || [];

        // Posts arrive presorted (newest-first) from the server.
        const convertedArticles = posts.map(convertToArticle);

        setArticles(convertedArticles);
        setCategoryCounts(data.categoryCounts || {});
        setHasMore(data.pagination?.hasMore ?? false);
        setRemainingCount(
          Math.max(
            0,
            (data.pagination?.total ?? convertedArticles.length) -
              convertedArticles.length,
          ),
        );
        setPage(1);
      } catch (error) {
        console.error("Error loading blog posts:", error);
        // Fallback to empty array
        setArticles([]);
      } finally {
        setIsLoading(false);
      }
    }

    fetchInitial();
  }, []);

  // All loaded articles are displayed; the server paginates and we accumulate.
  const displayedArticles = articles;

  // Whether the server reports more pages to fetch.
  const hasMoreArticles = hasMore;

  // Function to load more articles (fetches the next page from the server)
  const loadMoreArticles = async () => {
    if (loadingMore || !hasMoreArticles) return;

    setLoadingMore(true);
    try {
      const nextPage = page + 1;
      const response = await fetch(
        `/api/blog/posts/?page=${nextPage}&limit=${ITEMS_PER_PAGE}`,
      );
      const data: PostsResponse = await response.json();
      const posts = data.posts || [];
      const newArticles = posts.map(convertToArticle);

      setArticles((prev) => [...prev, ...newArticles]);
      setPage(nextPage);
      setHasMore(data.pagination?.hasMore ?? false);
      setRemainingCount(
        Math.max(
          0,
          (data.pagination?.total ?? 0) -
            (articles.length + newArticles.length),
        ),
      );
    } catch (error) {
      console.error("Error loading more articles:", error);
    } finally {
      setLoadingMore(false);
    }
  };

  // Category counts come from the server (computed over the whole corpus).
  const getCategoryCount = (categoryName: string) => {
    const normalizedName = categoryName.toLowerCase().replace(/\s+/g, "-");
    return categoryCounts[normalizedName] ?? 0;
  };

  // Update categories to reflect actual blog posts with dynamic counts
  const categories = [
    {
      name: "Software Development",
      description: "Programming best practices and tutorials",
      link: "/blog/software-development",
      icon: "💻",
      count: getCategoryCount("software-development"),
      color: "from-green-500 to-teal-600",
    },
    {
      name: "Machine Learning",
      description: "AI, ML algorithms, and deep learning insights",
      link: "/blog/machine-learning",
      icon: "🤖",
      count: getCategoryCount("machine-learning"),
      color: "from-purple-500 to-pink-600",
    },
    {
      name: "Finance & Markets",
      description: "Economics, investing, quant and how markets work",
      link: "/blog/trading",
      icon: "₿",
      count: getCategoryCount("trading"),
      color: "from-orange-500 to-yellow-500",
    },
    {
      name: "Paper Reading",
      description: "Research paper reviews and analysis",
      link: "/blog/paper-reading",
      icon: "📚",
      count: getCategoryCount("paper-reading"),
      color: "from-indigo-500 to-blue-600",
    },
    {
      name: "Notes",
      description: "Quick thoughts and learning notes",
      link: "/blog/notes",
      icon: "📝",
      count: getCategoryCount("notes"),
      color: "from-cyan-500 to-blue-600",
    },
  ];

  if (isLoading) {
    return (
      <FadeInWrapper duration={800}>
        <div className="flex flex-col min-h-screen items-center justify-center">
          <div className="animate-spin rounded-full h-32 w-32 border-b-2 border-blue-500"></div>
          <p className="mt-4 text-lg">Loading blog posts...</p>
        </div>
      </FadeInWrapper>
    );
  }

  if (articles.length === 0) {
    return (
      <FadeInWrapper duration={800}>
        <div className="flex flex-col min-h-screen items-center justify-center">
          <h1 className="text-4xl font-bold mb-4">No blog posts found</h1>
          <p className="text-lg text-gray-600">
            Check back later for new content!
          </p>
        </div>
      </FadeInWrapper>
    );
  }
  // Get featured article (first one) and other recent articles for the latest section
  const featuredArticle = displayedArticles[0];
  const recentArticles = displayedArticles.slice(1, 5); // Next 4 articles

  // The "All Articles" grid; the Latest section above is never filtered.
  const filtering = filter.status !== "all";
  const gridArticles = filtering
    ? filter.posts.map(convertToArticle)
    : displayedArticles;

  return (
    <FadeInWrapper duration={800}>
      <div
        className="flex flex-col min-h-screen transition-colors duration-300"
        style={{
          backgroundColor: "transparent",
          color: "var(--text-primary)",
        }}
      >
        <main className="flex-1">
          <div className="max-w-6xl mx-auto px-6 py-16">
            {/* Header */}
            <FadeInWrapper duration={600} delay={100}>
              <CategoryHero
                eyebrow="Writing"
                title="Blog"
                accent="var(--accent)"
                description="Long-form notes on software, machine learning, research papers and markets: how things work, written down carefully enough to be useful."
                stats={[
                  {
                    value: Object.values(categoryCounts)
                      .reduce((sum, n) => sum + n, 0)
                      .toLocaleString("en-US"),
                    label: "articles",
                  },
                  {
                    value: Object.values(categoryCounts).filter((n) => n > 0)
                      .length,
                    label: "categories",
                  },
                ]}
              />
            </FadeInWrapper>

            <ReadingPanel />

            {/* Latest Articles Section */}
            {featuredArticle && (
              <FadeInWrapper duration={600} delay={200}>
                <div className="mb-16">
                  <h2 className="text-3xl font-bold mb-8 gradient-text-green">
                    Latest Articles
                  </h2>

                  {/* Featured Article - Two Column Layout */}
                  <div
                    className="mb-12 rounded-2xl border overflow-hidden"
                    style={{
                      backgroundColor: "var(--card-bg)",
                      borderColor: "var(--card-border)",
                    }}
                  >
                    <div className="grid md:grid-cols-5 gap-0">
                      {/* Left: Featured Image (60%) */}
                      <div className="md:col-span-3 relative w-full aspect-[672/366]">
                        <ReadBadge slug={featuredArticle.link.replace("/blog/", "")} className="absolute top-3 left-3 z-10" />
                        <SaveButton slug={featuredArticle.link.replace("/blog/", "")} title={featuredArticle.title} className="absolute bottom-3 right-3 z-10" />
                        <Image
                          {...getCardImageProps(featuredArticle)}
                          alt={featuredArticle.title}
                          fill
                          className="object-cover"
                          sizes="(max-width: 768px) 100vw, 60vw"
                          quality={70}
                          placeholder="blur"
                          blurDataURL={BLUR_DATA_URL}
                          priority
                          fetchPriority="high"
                        />
                        <div className="absolute inset-0 bg-gradient-to-t from-black/20 to-transparent"></div>
                      </div>

                      {/* Right: Article Info (40%) */}
                      <div className="md:col-span-2 p-8 flex flex-col justify-center md:overflow-hidden">
                        <div className="mb-4">
                          <span
                            className="text-sm font-bold uppercase tracking-wider"
                            style={{ color: "var(--accent)" }}
                          >
                            {categoryLabel(featuredArticle.category)}
                          </span>
                        </div>
                        <h3
                          className="text-2xl md:text-3xl font-bold mb-4 leading-tight"
                          style={{ color: "var(--text-primary)" }}
                        >
                          <a
                            href={featuredArticle.link}
                            className="hover:text-[var(--accent)] transition-colors duration-300"
                          >
                            {featuredArticle.title}
                          </a>
                        </h3>
                        <div
                          className="text-sm flex items-center gap-4 mb-4"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          <span>{formatDateMedium(featuredArticle.date)}</span>
                          <span>•</span>
                          <span>{featuredArticle.readTime}</span>
                        </div>
                        <p
                          className="text-base leading-relaxed mb-6 line-clamp-4"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {featuredArticle.summary}
                        </p>
                        <a
                          href={featuredArticle.link}
                          className="inline-flex items-center gap-2 text-sm font-medium hover:gap-3 transition-all duration-300"
                          style={{ color: "var(--accent)" }}
                        >
                          Read Article
                          <svg
                            className="w-4 h-4"
                            fill="none"
                            stroke="currentColor"
                            viewBox="0 0 24 24"
                          >
                            <path
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              strokeWidth={2}
                              d="M9 5l7 7-7 7"
                            />
                          </svg>
                        </a>
                      </div>
                    </div>
                  </div>

                  {/* Four Column Grid of Recent Articles */}
                  {recentArticles.length > 0 && (
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                      {recentArticles.map((article, idx) => (
                        <div
                          key={article.link}
                          className="group rounded-lg border overflow-hidden transition-all duration-300 hover:shadow-lg hover:scale-[1.02]"
                          style={{
                            backgroundColor: "var(--card-bg)",
                            borderColor: "var(--card-border)",
                          }}
                        >
                          <div className="relative h-32 overflow-hidden">
                            <ReadBadge slug={article.link.replace("/blog/", "")} className="absolute top-3 left-3 z-10" />
                            <SaveButton slug={article.link.replace("/blog/", "")} title={article.title} className="absolute bottom-3 right-3 z-10" />
                            <Image
                              {...getCardImageProps(article)}
                              alt={article.title}
                              fill
                              className="object-cover transition-transform duration-300 group-hover:scale-105"
                              sizes="(max-width: 768px) 100vw, (max-width: 1200px) 50vw, 25vw"
                              quality={70}
                              placeholder="blur"
                              blurDataURL={BLUR_DATA_URL}
                              priority={idx < 3}
                              fetchPriority={idx < 3 ? "high" : "auto"}
                            />
                          </div>
                          <div className="p-4">
                            <div className="mb-2">
                              <span
                                className="text-xs font-medium uppercase tracking-wider"
                                style={{ color: "var(--accent)" }}
                              >
                                {categoryLabel(article.category)}
                              </span>
                            </div>
                            <h4
                              className="text-sm font-semibold mb-2 leading-tight line-clamp-2 group-hover:text-[var(--accent)] transition-colors duration-300"
                              style={{ color: "var(--text-primary)" }}
                            >
                              <a href={article.link}>{article.title}</a>
                            </h4>
                            <div
                              className="text-xs flex items-center gap-2"
                              style={{ color: "var(--text-secondary)" }}
                            >
                              <span>{formatDateShort(article.date)}</span>
                              <span>•</span>
                              <span>{article.readTime}</span>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </FadeInWrapper>
            )}

            {/* All Articles Section */}
            <FadeInWrapper duration={600} delay={400}>
              <div>
                {/* Section Title */}
                <div className="text-center mb-12">
                  <h2 className="text-4xl font-bold gradient-text-orange mb-4">
                    All Articles
                  </h2>
                  <p
                    className="text-lg max-w-2xl mx-auto"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Explore all our articles across different categories and
                    topics
                  </p>
                </div>

                {/* Category Filter */}
                <div className="flex flex-wrap justify-center gap-3 mb-12">
                  {categories.map((category) => (
                    <a
                      key={category.name}
                      href={category.link}
                      className="group px-6 py-3 rounded-full border transition-all duration-300 hover:scale-105 hover:shadow-md"
                      style={{
                        backgroundColor: "var(--surface)",
                        borderColor: "var(--border)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <div className="flex items-center gap-2">
                        <span className="text-lg group-hover:scale-110 transition-transform duration-300">
                          {category.icon}
                        </span>
                        <span className="font-medium">{category.name}</span>
                        <span
                          className="text-sm px-2 py-1 rounded-full"
                          style={{
                            backgroundColor: "var(--accent-subtle)",
                            color: "var(--accent)",
                          }}
                        >
                          {category.count}
                        </span>
                      </div>
                    </a>
                  ))}
                </div>

                {/* Reading status */}
                <div className="flex flex-col items-center gap-2 mb-8">
                  <ReadFilterChips
                    value={filter.status}
                    onChange={filter.setStatus}
                  />
                  {filtering && !filter.pending && !filter.error && (
                    <p
                      className="text-sm"
                      aria-live="polite"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {filter.total.toLocaleString("en-US")} {filter.status}{" "}
                      articles
                    </p>
                  )}
                </div>

                {/* Three Column Article Grid */}
                {filtering && filter.error && (
                  <div className="text-center py-6">
                    <p className="mb-3">Couldn&apos;t load this filter.</p>
                    <button
                      type="button"
                      onClick={filter.retry}
                      className="underline underline-offset-2"
                      style={{ color: "var(--accent)" }}
                    >
                      Try again
                    </button>
                  </div>
                )}
                {filtering && filter.pending ? (
                  <div className="flex justify-center py-12">
                    <div
                      className="animate-spin rounded-full h-8 w-8 border-b-2"
                      style={{ borderColor: "var(--accent)" }}
                    ></div>
                  </div>
                ) : gridArticles.length > 0 ? (
                  <>
                    <ArticleGrid>
                      {gridArticles.map((article, index) => (
                        <FadeInWrapper
                          key={`${article.link}-${index}`}
                          duration={400}
                          delay={500 + index * 50}
                        >
                          <ArticleCard
                            article={convertToLibArticle(
                              article,
                              article.link.replace("/blog/", ""),
                            )}
                            index={index}
                            variant="default"
                          />
                        </FadeInWrapper>
                      ))}
                    </ArticleGrid>

                    {(filtering ? filter.hasMore : hasMoreArticles) && (
                      <div className="flex justify-center mt-12">
                        <button
                          onClick={filtering ? filter.loadMore : loadMoreArticles}
                          disabled={filtering ? filter.loading : loadingMore}
                          className="px-8 py-4 rounded-lg font-medium transition-all duration-300 hover:scale-105 hover:shadow-lg disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:scale-100 border"
                          style={{
                            backgroundColor: (filtering ? filter.loading : loadingMore)
                              ? "var(--surface)"
                              : "var(--accent)",
                            color: (filtering ? filter.loading : loadingMore)
                              ? "var(--text-secondary)"
                              : "white",
                            borderColor: (filtering ? filter.loading : loadingMore)
                              ? "var(--border)"
                              : "var(--accent)",
                          }}
                        >
                          {(filtering ? filter.loading : loadingMore) ? (
                            <div className="flex items-center gap-3">
                              <div
                                className="inline-block animate-spin rounded-full h-5 w-5 border-b-2"
                                style={{ borderColor: "var(--accent)" }}
                              ></div>
                              Loading more articles...
                            </div>
                          ) : (
                            `Load More Articles (${Math.min(
                              ITEMS_PER_PAGE,
                              filtering
                                ? filter.total - filter.posts.length
                                : remainingCount,
                            )} more)`
                          )}
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="text-center py-12">
                    <p
                      className="text-lg"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {filter.status === "read"
                        ? "You haven't read any articles yet."
                        : filter.status === "unread"
                          ? "You've read everything!"
                          : "No articles found."}
                    </p>
                  </div>
                )}
              </div>
            </FadeInWrapper>
          </div>
        </main>
      </div>
    </FadeInWrapper>
  );
}
