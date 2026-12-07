import { describe, expect, it } from "vitest";
import { syncSiteScripts } from "../src/background/sites";
import { ADAPTED_SITES, addedSite, DEFAULT_SITES, DEFAULTS, defaultOn, defaultSite, domainKey, originsFor, siteEnabled, switchKey } from "../src/shared/settings";
import sites from "../src/shared/sites.json";

/** Just enough of chrome.permissions, chrome.runtime and chrome.scripting for syncSiteScripts. */
function fakeChrome(origins: string[], registered: string[]) {
  const scripts = new Map(registered.map((o) => [`site:${o}`, o]));
  const c = {
    permissions: { getAll: async () => ({ origins }) },
    runtime: { getManifest: () => ({ content_scripts: [{ matches: ["https://*.linkedin.com/*"], js: ["content.js"] }] }) },
    scripting: {
      getRegisteredContentScripts: async () => [...scripts.keys()].map((id) => ({ id })),
      unregisterContentScripts: async ({ ids }: { ids: string[] }) => ids.forEach((id) => scripts.delete(id)),
      registerContentScripts: async (list: { id: string; matches: string[] }[]) =>
        list.forEach((s) => scripts.set(s.id, s.matches[0])),
    },
  };
  return { c: c as unknown as typeof chrome, scripts };
}

describe("syncSiteScripts (shareable build)", () => {
  it("registers the content script for each granted site, not the manifest's own", async () => {
    const { c, scripts } = fakeChrome(["https://*.linkedin.com/*", "https://example.org/*"], []);
    expect(await syncSiteScripts(c)).toEqual({ added: ["site:https://example.org/*"], removed: [] });
    expect([...scripts.values()]).toEqual(["https://example.org/*"]);
  });

  it("unregisters sites whose access was removed, and leaves current ones alone", async () => {
    const { c, scripts } = fakeChrome(["https://b.example/*"], ["https://a.example/*", "https://b.example/*"]);
    expect(await syncSiteScripts(c)).toEqual({ added: [], removed: ["site:https://a.example/*"] });
    expect([...scripts.values()]).toEqual(["https://b.example/*"]);
  });
});

describe("adapted sites", () => {
  it("come from sites.json, which build.mjs also reads for the share manifest", () => {
    expect(ADAPTED_SITES).toEqual(sites.sites.flatMap((s) => [s.site, ...(("also" in s && s.also) || [])]));
    expect(defaultOn("www.linkedin.com")).toBe(true);
    expect(defaultSite("gist.github.com")).toBe("github.com");
    expect(defaultOn("old.reddit.com")).toBe(true);
    expect(defaultOn("noahpinion.substack.com")).toBe(true);
    expect(defaultOn("team.notion.site")).toBe(true);
    expect(defaultOn("example.org")).toBe(false);
  });
});

describe("site switches", () => {
  const s = (patch: Partial<typeof DEFAULTS> = {}) => ({ ...DEFAULTS, ...patch });
  it("are on for default sites, off elsewhere until every other site is switched on", () => {
    expect(siteEnabled(s(), "x.com")).toBe(true);
    expect(siteEnabled(s(), "www.nytimes.com")).toBe(false);
    expect(siteEnabled(s({ allSites: true }), "www.nytimes.com")).toBe(true);
  });
  it("are one switch per default site, for all its domains and subdomains, in the popup and the options page", () => {
    expect(siteEnabled(s({ sites: { "github.com": false } }), "gist.github.com")).toBe(false);
    expect(siteEnabled(s({ sites: { "x.com": false } }), "twitter.com")).toBe(false);
    expect(siteEnabled(s({ sites: { "notion.so": false } }), "team.notion.site")).toBe(false);
    expect(siteEnabled(s({ sites: { "threads.com": false } }), "www.threads.net")).toBe(false);
    expect(["www.twitter.com", "threads.net", "old.reddit.com"].map((h) => switchKey(s(), h))).toEqual(["x.com", "threads.com", "reddit.com"]);
    expect(DEFAULT_SITES.map((d) => d.name).filter((n) => /X|Threads|Notion/.test(n))).toEqual(["Notion", "Threads", "X"]);
    expect(DEFAULT_SITES.map((d) => d.name)).toEqual(
      ["Facebook", "GitHub", "LinkedIn", "Medium", "Notion", "Reddit", "Substack", "Threads", "X"],
    );
  });
  it("on other sites: an added site covers its subdomains, and 'All others' covers everything", () => {
    const added = s({ sites: { "mysite.xyz": true, "news.example.org": true } });
    expect(siteEnabled(added, "mysite.xyz")).toBe(true);
    expect(siteEnabled(added, "blog.mysite.xyz")).toBe(true);
    expect(siteEnabled(added, "notmysite.xyz")).toBe(false);
    expect(siteEnabled(added, "example.org")).toBe(false);
    expect(siteEnabled(added, "a.news.example.org")).toBe(true);
    expect(addedSite(added, "www.blog.mysite.xyz")).toBe("mysite.xyz");
    expect(switchKey(added, "blog.mysite.xyz")).toBe("mysite.xyz"); // the popup switches the entry that covers it
    expect(switchKey(added, "www.nytimes.com")).toBe("nytimes.com");
    // a switched-off entry (older versions wrote these) is the same as none; "All others" overrides the list
    expect(siteEnabled(s({ sites: { "nytimes.com": false } }), "www.nytimes.com")).toBe(false);
    expect(siteEnabled(s({ allSites: true, sites: { "nytimes.com": false } }), "www.nytimes.com")).toBe(true);
  });

  it("clean up a typed domain, and turn it into the access the shareable build asks for", () => {
    expect(["MySite.xyz", "https://www.mysite.xyz/a/page?q=1", "mysite.xyz.", " blog.mysite.xyz "].map(domainKey)).toEqual([
      "mysite.xyz",
      "mysite.xyz",
      "mysite.xyz",
      "blog.mysite.xyz",
    ]);
    expect(["localhost:8080", "127.0.0.1", "http://192.168.1.4/"].map(domainKey)).toEqual(["localhost", "127.0.0.1", "192.168.1.4"]);
    expect(["", "not a site", "mysite", "my_site.xyz", "-bad.com"].map(domainKey)).toEqual([null, null, null, null, null]);
    expect(originsFor("mysite.xyz")).toEqual(["https://*.mysite.xyz/*", "http://*.mysite.xyz/*"]);
    expect(originsFor("127.0.0.1")).toEqual(["https://127.0.0.1/*", "http://127.0.0.1/*"]);
  });
});
