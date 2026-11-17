import shared from "../../shared/content/en.json";
import own from "./en.json";

/** The words of the Umbra pages, with the shared words. */
export const content = { ...shared, ...own };
export { fill, parts, slug } from "../../shared/content";
