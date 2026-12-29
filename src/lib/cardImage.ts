/**
 * Server-only. Turns a post's frontmatter cover into the URL a listing card
 * should load. Needs the image manifest (several MB), so it must never be
 * imported from a client component.
 */
import { imageDims, toWebp, toCoverThumb } from "./imageRewrite";

export function resolveCardImage(image: string): string {
  if (!image) return "";
  return imageDims(image)?.cover ? toCoverThumb(image) : toWebp(image);
}
