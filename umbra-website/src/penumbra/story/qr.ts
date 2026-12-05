/** The address the QR code on the story's last slide opens: the public deck, slide 1 (decided 2026-12-05). Only a
 *  build for the public site sets VITE_PUBLIC_URL (npm run build:penumbra, deploy/azure/deploy.ps1); without it there
 *  is no code, because a code for localhost is one no phone can open. */
export function deckAddress(publicUrl: string | undefined): string | null {
  if (!publicUrl || !/^https?:\/\//.test(publicUrl)) return null;
  return new URL("story.html", publicUrl.endsWith("/") ? publicUrl : publicUrl + "/").href;
}
