/** The pages every area links to, and the file of any page. A page's id is the data-page of its html file. */
export const INTRO = "./index.html";
export const PENUMBRA = "./penumbra.html";
export const UMBRA = "./umbra.html";

/** The file of a page, as links write it. */
export function hrefOf(page: string): string {
  return page === "intro" ? INTRO : `./${page}.html`;
}
