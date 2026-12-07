// The shareable build's manifest runs the content script only on the adapted sites (src/shared/sites.json). Any other
// site the user switches on in the popup grants this extension that one origin (optional_host_permissions), and the
// content script is registered for exactly the origins granted: the background calls this whenever permissions
// change, and at install and startup. Removing a site's access in Chrome unregisters its script.

const PREFIX = "site:";

export async function syncSiteScripts(c: typeof chrome = chrome): Promise<{ added: string[]; removed: string[] }> {
  const granted = (await c.permissions.getAll()).origins ?? [];
  const fixed = new Set(c.runtime.getManifest().content_scripts?.flatMap((s) => s.matches ?? []) ?? []);
  const want = new Map(granted.filter((o) => !fixed.has(o)).map((o) => [PREFIX + o, o]));
  const have = await c.scripting.getRegisteredContentScripts();
  const removed = have.filter((s) => s.id.startsWith(PREFIX) && !want.has(s.id)).map((s) => s.id);
  if (removed.length) await c.scripting.unregisterContentScripts({ ids: removed });
  const known = new Set(have.map((s) => s.id));
  const add = [...want].filter(([id]) => !known.has(id));
  if (add.length) {
    await c.scripting.registerContentScripts(
      add.map(([id, origin]) => ({ id, matches: [origin], js: ["content.js"], runAt: "document_idle" as const })),
    );
  }
  return { added: add.map(([id]) => id), removed };
}
