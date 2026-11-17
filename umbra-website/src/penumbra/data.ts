import { useData as useSiteData } from "../shared/hooks/useData";

/** One of the files penumbra/analysis/site_data.py builds (umbra-website/public/data/penumbra). Every number on the
 *  Penumbra pages comes from one. */
export function useData<T>(name: string) {
  return useSiteData<T>(`penumbra/${name}`);
}
