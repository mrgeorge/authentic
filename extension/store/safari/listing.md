# Safari listing (Mac App Store)

> Written with Claude Code.

**Not submitted yet.** Safari takes web extensions only inside an app, so Authentic for Safari is a small macOS app on
the Mac App Store that carries the extension. This file has everything for that submission that doesn't need an
Apple account: the App Store Connect fields, the screenshots, the review notes, what the app around the extension
needs, the facts about enrolling, and a checklist for the day the account is ready. The maintainer does every
upload and submission (AGENTS.md, "Stores").

The Apple facts below were checked on Apple's own pages on 17 December 2026, and each links to its page. The text
follows the Firefox listing (`store/firefox/listing.md`), changed for Safari and the Mac.

## Two decisions before submitting

**1. Should the app carry the weights?** The Safari build (`AUTHENTIC_BROWSER=safari`, README, "Safari") downloads
the model's weights (about 1.1 GB) from Hugging Face on first use, as the Firefox and Edge builds do. Two of Apple's
review guidelines touch this:

- [2.4.5 (iv)](https://developer.apple.com/app-store/review/guidelines/#2.4.5), for Mac App Store apps: "They may not
  download or install standalone apps, kexts, additional code, or resources to add functionality or significantly
  change the app from what we see during the review process." The weights are data, checked against SHA-256 hashes
  built into the extension, and the reviewer sees the same model work, so the review notes below explain this. But a
  reviewer could still read the download as "resources to add functionality".
- [4.2.3 (ii)](https://developer.apple.com/app-store/review/guidelines/#4.2.3): "If your app needs to download
  additional resources in order to function on initial launch, disclose the size of the download and prompt users
  before doing so." Today the extension starts the download on the first post it labels, without asking. The app's
  screen (below) states the size, but the extension doesn't ask first.

A macOS app may be up to 200 GB uncompressed
([Maximum build file sizes](https://developer.apple.com/help/app-store-connect/reference/app-uploads/maximum-build-file-sizes/)),
so the app could carry the weights inside it, as the Chrome store package does. That removes both questions and the
Hugging Face paragraph of the privacy policy. It needs a Safari build that packs the weights instead of downloading
them, and a test that Safari loads 1.1 GB from the extension's own files within WebKit's 4 GB page limit. **The
recommendation is to carry the weights**, if that test passes. If the download stays, the extension should ask
before it starts (a one-time "Download the model, about 1.1 GB?" in the popup or on the first label), which is a
change to the extension for every browser that downloads. The rest of this file is written for the build as it is
today (download on first use); the lines to change if the weights move inside are marked _(download)_.

**2. Xcode, or App Store Connect's packager?** Apple now offers two ways to wrap the extension in an app:

- **On a Mac with Xcode:** `xcrun safari-web-extension-packager` makes an Xcode project with a macOS app that
  installs the extension in Safari; you build, sign and upload it from Xcode
  ([Packaging a web extension for Safari](https://developer.apple.com/documentation/safariservices/packaging-a-web-extension-for-safari)).
  The tool used to be named `safari-web-extension-converter` (the README still says that; same tool).
- **In App Store Connect, from any browser:** upload the extension's files in Users and Access › Xcode Cloud ›
  Safari Web Extension Packager, which "assembles the app for your extension" and hands the build to TestFlight.
  It needs no Mac or Xcode; the packaging time comes out of the 25 hours a month of Xcode Cloud included in the
  membership
  ([Packaging and distributing Safari Web Extensions with App Store Connect](https://developer.apple.com/documentation/safariservices/packaging-and-distributing-safari-web-extensions-with-app-store-connect)).

**The checklist uses Xcode**, because the app's screen has to say more than the template does (next section), and
Xcode lets you edit it and test the signed app locally before uploading. The web packager is the fallback if Xcode
gets in the way; Apple's page doesn't say what its generated app shows, so look at it in TestFlight before
submitting.

## The app around the extension

What the packager makes ([Packaging a web extension for Safari](https://developer.apple.com/documentation/safariservices/packaging-a-web-extension-for-safari)):
an Xcode project, "configured with a macOS app or iOS app that installs the extension in Safari", with the extension's
files inside. Apple's page doesn't describe the app's window. Xcode's template has been one window that says whether
the extension is turned on, with a button that opens Safari's extension settings; check what it shows once it is
generated.

What Apple's guidelines ask beyond that:

- [4.4 Extensions](https://developer.apple.com/app-store/review/guidelines/#4.4): apps containing extensions "should
  include some functionality, such as help screens and settings interfaces where possible", and must "clearly and
  accurately disclose what extensions are made available in the app's marketing text". The extensions "may not
  include marketing, advertising, or in-app purchases."
- [4.4.2 Safari extensions](https://developer.apple.com/app-store/review/guidelines/#4.4.2): they "must run on the
  current version of Safari" and "should not claim access to more websites than strictly necessary to function."
  Authentic asks for its nine sites up front and for any other site only when the user switches it on (optional
  permissions), which fits.
- [4.2 Minimum functionality](https://developer.apple.com/app-store/review/guidelines/#4.2): an app "should include
  features, content, and UI that elevate it beyond a repackaged website". Here the work is done by the extension; the
  app is its installer and help screen, which is what 4.4 describes for extension apps.
- [5.1.1 (i)](https://developer.apple.com/app-store/review/guidelines/#5.1.1): every app must link to its privacy policy
  "in the App Store Connect metadata field and within the app in an easily accessible manner". The template doesn't,
  so the app's screen needs the link.
- [4.2.3 (ii)](https://developer.apple.com/app-store/review/guidelines/#4.2.3): state the download's size
  _(download)_.
- [2.4.5](https://developer.apple.com/app-store/review/guidelines/#2.4.5): sandboxed, submitted with Xcode's tools,
  no auto-launch, updates only through the Mac App Store. The template app is sandboxed and does none of the rest.

So replace the template's text with a short help screen. Its text, to put in the generated app's HTML (or SwiftUI)
view in place of the template's sentence:

> **Authentic: Detect AI Text**
>
> Authentic is a Safari extension. It labels posts, comments and documents that read as AI-written, and highlights
> the passages that read that way. The model runs on your Mac's GPU; the text you read never leaves your Mac.
>
> **Turn it on.** [The template's status line and its "Quit and Open Safari Settings…" button go here.] In Safari's
> Settings › Extensions, tick Authentic. Then open LinkedIn, X, Threads, Facebook, Reddit, Medium, Substack, GitHub
> or Notion, click Authentic's button in the toolbar, and allow it on that site. To use it on other sites, switch
> them on from the same button.
>
> **The first run** downloads the model once, about 1.1 GB, from huggingface.co, and keeps it in Safari's cache.
> After that it loads from the cache. _(download)_
>
> **What it needs:** Safari 26 or later, and a GPU that supports 16-bit floats in WebGPU (Macs with Apple silicon do).
>
> A label is a signal to read more closely, not proof of how a text was written.
>
> [Privacy policy](https://authentic.mattneligeorge.com/privacy/) · [Help and source](https://github.com/mrgeorge/authentic)

The app needs no other features: settings live in the extension's popup and options page, inside Safari.

## App Store Connect: the new app

[Create an app record](https://developer.apple.com/help/app-store-connect/create-an-app-record/add-a-new-app/) with:

- **Platforms:** macOS only. The build is untested on iPhone and iPad (README, "Safari"), so leave iOS off
  (`--macos-only` below).
- **Name:** `Authentic: Detect AI Text`, the store builds' name. It is 25 characters; Apple's limit is 2 to 30
  ([App information](https://developer.apple.com/help/app-store-connect/reference/app-information/app-information/)).
  If App Store Connect says the name is taken, use `Authentic – AI Text Labels` (26).
- **Primary language:** English (U.S.).
- **Bundle ID:** `com.mattneligeorge.authentic` (reverse domain of the site). The packager names the extension
  inside it `com.mattneligeorge.authentic.Extension`. A bundle ID can't be changed after the first build is uploaded.
- **SKU:** `authentic-safari` (never shown to users).
- **User access:** Full access.

## App information

- **Subtitle** (30 characters at most; this is 30): `Spot AI-written text in Safari`
- **Category:** primary **Safari Extensions** ("Apps that offer extensions to help enhance and customize the web
  browsing experience on Safari"), secondary **Productivity**
  ([Categories](https://developer.apple.com/app-store/categories/)).
- **Content rights:** "Yes, it contains, shows or accesses third-party content, and I have the rights." The model is
  derived from Qwen3.5-2B-Base (Apache 2.0) and the extension reads the pages the user opens. Apple's rule: apps that
  "contain, show, or access third-party content must have all the necessary rights to that content or be otherwise
  permitted to use it"
  ([App information](https://developer.apple.com/help/app-store-connect/reference/app-information/app-information/)).
- **Privacy policy URL** (required for macOS apps, same page): https://authentic.mattneligeorge.com/privacy/, with the
  Safari paragraph below added first.
- **License agreement:** Apple's standard EULA.

## Age rating

Apple builds the rating from a questionnaire
([Age ratings values and definitions](https://developer.apple.com/help/app-store-connect/reference/app-information/age-ratings-values-and-definitions/),
[Set an app age rating](https://developer.apple.com/help/app-store-connect/manage-app-information/set-an-app-age-rating/)).
Answer:

- **In-app controls** (parental controls, age assurance): none.
- **Capabilities:** all No. That includes **Unrestricted Web Access** ("Users can navigate to any webpage within the
  app or freely browse the web"): the app has no browser of its own; the extension works inside Safari. And
  **User-Generated Content**, **Social Media**, **Messaging and Chat**: the extension labels posts on social sites
  but shows, spreads and sends nothing. **Shared Location**, **Advertising**: No.
- **Mature themes, medical or wellness, sexuality or nudity, violence:** None for every item.
- **Chance-based activities** (gambling, simulated gambling, contests, loot boxes): No / None.
- **Age categories / override:** Not applicable. **Age suitability URL:** leave empty.

That gives **4+** ("Apps with this rating contain no objectionable material").

## App Privacy: Data Not Collected

In App Store Connect's App Privacy section, answer **"No, we do not collect data from this app"**, which shows as
"Data Not Collected". Apple's definition
([App privacy details](https://developer.apple.com/app-store/app-privacy-details/)): "'Collect' refers to transmitting
data off the device in a way that allows you and/or your third-party partners to access it for a period longer than
what is necessary to service the transmitted request in real time." Why nothing qualifies:

- **The text it reads** is scored on the Mac's GPU, inside Safari, and never sent anywhere. Apple: "Data that is
  processed only on device is not 'collected' and does not need to be disclosed."
- **What it stores** stays in Safari's extension storage on the Mac: settings, and (unless switched off) one row per
  labeled text with the time, the site, the word count, the verdict and the first 16 hex digits of the text's
  SHA-256, never the text, kept for eight days (`src/shared/activity.ts`). None of it leaves the Mac.
- **No analytics, ads, accounts or third-party SDKs.** Apple's "third-party partners" are "analytics tools,
  advertising networks, third-party SDKs, or other external vendors whose code you've added to your app"; the app
  has none.
- **The model download** _(download)_: one HTTPS request per weight file to huggingface.co, pinned to one commit,
  with no cookies and no text. Hugging Face sees the Mac's IP address, as for any download, and the developer receives
  nothing. Apple's page says an IP address "sent on a server call and not retained" needn't be disclosed.

## Version information

### Promotional text

170 characters at most; this is 168. It can be changed without a new build
([Platform version information](https://developer.apple.com/help/app-store-connect/reference/app-information/platform-version-information/)).

Labels posts, comments and docs that read as AI-written, right where you read them in Safari. The model runs on your Mac's GPU; the text you read never leaves your Mac.

### Description

Plain text, 4,000 characters at most (same page). It names no other browser: guideline
[2.3.10](https://developer.apple.com/app-store/review/guidelines/#2.3.10) asks metadata to focus on Apple's platforms.

```text
Authentic labels posts, comments and documents that read as AI-written as you scroll in Safari, and highlights the passages that read that way. It is a free research preview.

Authentic is a Safari extension. After you install it, open the app once and turn the extension on in Safari's Settings, under Extensions.

HOW IT WORKS
• A detector model (fine-tuned from Qwen3.5-2B-Base, 4-bit) runs on your Mac's GPU with WebGPU. The text you read is scored inside Safari and is never sent anywhere.
• The first time it runs, it downloads the model once (about 1.1 GB) from Hugging Face and keeps it in Safari's cache. After that it loads from the cache, with no download.
• It runs on LinkedIn, X, Threads, Facebook, Reddit, Medium, Substack, GitHub and Notion. You can switch it on for other sites, one at a time, from its toolbar button; Safari asks you for access to each.

WHAT YOU SEE
• A label in each post's header: "Reads as AI", "Reads as part AI", "Unclear", "Reads as human" or "Too short to tell" (under 75 words there is no verdict).
• Click it for the details: how strong the signal is, the share of the text that reads as AI-written or AI-edited, and the passages that read that way.
• An activity page shows how much of what you read was labeled each way, site by site. Only counts are kept, on your Mac, and you can switch them off.

LIMITS
• A label is a signal to read more closely, not proof of how a text was written. Don't use it to judge people's writing.
• The bands are set so that at most about 1 in 100 human-written validation texts reads as AI. It misses some AI text, more often from tools it wasn't trained on: about 1 in 10 in one test. Text that AI lightly polished often reads as human.
• It is tuned for English work writing: posts, announcements, proposals, docs and emails.

WHAT IT NEEDS
• Safari 26 or later.
• A GPU that supports 16-bit floats in WebGPU (Macs with Apple silicon do), and about 1.1 GB of disk for the model.

PRIVACY
No account, no analytics, no tracking. The text you read never leaves your Mac.

The model is offered free of charge for non-commercial use (CC BY-NC-SA 4.0 for our changes; Apache 2.0 for the parts from Qwen3.5-2B-Base). The extension's code is Apache 2.0 and open source: https://github.com/mrgeorge/authentic
```

The "first time it runs" bullet is the _(download)_ line: if the app carries the weights, replace it with "The model
comes inside the app (about 1.1 GB); nothing is downloaded."

### Keywords

100 bytes at most; this is 99. Apple: don't repeat the app's name, and "Names of other apps or companies aren't
allowed" (same page), so no ChatGPT or LinkedIn here.

```text
ai detector,ai checker,ai writing,ai generated,chatbot,llm,writing,highlight,on-device,privacy,feed
```

### URLs

- **Support URL:** https://authentic.mattneligeorge.com/ (required). Apple: it "must lead to actual contact
  information (legal address, email address, telephone number), as may be required by local law"; the site shows
  authentic@mattneligeorge.com. GitHub issues (https://github.com/mrgeorge/authentic/issues) are linked from the app.
- **Marketing URL:** https://authentic.mattneligeorge.com/
- **Copyright:** `2026 Matt Neligeorge` (Apple adds the ©).
- **Version:** the extension's version (`manifest.json`, for example `0.3.22`). **Build:** 1, then one more for each
  upload of the same version.

## Screenshots

Mac screenshots are 16:10 at 1280 × 800, 1440 × 900, 2560 × 1600 or 2880 × 1800, one to ten, PNG or JPEG without
transparency
([Screenshot specifications](https://developer.apple.com/help/app-store-connect/reference/app-information/screenshot-specifications/)).
Guideline [2.3.3](https://developer.apple.com/app-store/review/guidelines/#2.3.3): "Screenshots should show the app
in use"; text overlays are allowed.

`store/safari/screenshots/` (2880 × 1800): the other stores' slides drawn at 2.25 pixels per point
(`node e2e/store-slides.mjs --mac`). They name no browser. Upload them in this order:

1. `1-feed.png`
2. `2-details.png`
3. `6-doc.png`
4. `3-activity.png` (example data, as the slide says)
5. `4-private.png`
6. `5-careful.png`

The crops inside them come from the 1280 × 800 captures, scaled up, except the activity view, which was captured at
2.25x. For sharper crops, run the captures at 2.25x when the GPU is free (it loads the real model) and redraw:

```bash
cd extension && node e2e/store-screenshots.mjs --mac && node e2e/store-activity.mjs --mac && node e2e/store-slides.mjs --mac
```

`store-screenshots.mjs` needs `dist/` built with the in-browser engine and `dist-share/` (its header says how). The
captures go to `store/captures/mac/`, which the slides use when they are there. The pictures show the extension's UI
on the synthetic fixture pages, as for the other stores. They come from Chromium, not Safari, but nothing of the
browser around the page is in them. Real Safari screenshots aren't needed for this.

## Notes for App Review

App Review Information, Notes: 4,000 bytes at most
([Platform version information](https://developer.apple.com/help/app-store-connect/reference/app-information/platform-version-information/)).
No sign-in is needed. The contact name, email and phone in that section are for App Review, not the product page.

> Authentic is a Safari web extension; this app installs it and explains how to turn it on. It labels text on web
> pages that reads as AI-written, using a 2B-parameter classifier that runs on the Mac's GPU with WebGPU. No page
> text leaves the Mac. There is no account, sign-in, purchase, analytics or ads.
>
> To test:
> 1. Open the Authentic app, click the button to open Safari's settings, and tick Authentic under Extensions.
> 2. In Safari, open a Reddit thread or a Medium article (neither needs a sign-in). Click Authentic's toolbar button
>    and allow it on the site.
> 3. The first time, the extension downloads the model's weights, about 1.1 GB, from huggingface.co (a pinned commit of
>    https://huggingface.co/mattneligeorge/authentic-v1-webgpu). Posts show a "Downloading model" label with progress
>    meanwhile; it takes a few minutes on a fast connection. Later loads read Safari's cache and download nothing.
> 4. Each post or article then gets a label in its header ("Reads as AI", "Reads as human", "Unclear", ...). Click a
>    label for the details and the highlighted passages. The toolbar popup lists the sites and has an options page
>    with an activity view (counts only).
>
> About the download (guideline 2.4.5): the weights are data, not code. The extension's code, the compiled model
> library (engine/model.wasm, built with MLC-LLM and Apache TVM, WebGPU shaders) and the list of the weight files
> with their SHA-256 hashes are all in this build. Every downloaded file must match its listed hash and size before it
> is used, so the download can't change what the extension does. The app's window states the download's size before
> the extension is turned on.
>
> Requirements: Safari 26 or later, and a GPU with WebGPU's 16-bit float support (Macs with Apple silicon). Tested
> on Safari 27.2 on macOS 27.2 with Apple silicon. Without WebGPU, the toolbar popup says what is missing.
>
> Source and build instructions: https://github.com/mrgeorge/authentic (extension/README.md, "Safari").

If the app carries the weights, drop step 3's download and the "About the download" paragraph.

## Pricing and availability

- **Price:** Free.
- **Availability:** all countries and regions, once the EU trader question (below) is answered.

## Privacy policy

For https://authentic.mattneligeorge.com/privacy/, add Safari to the opening line ("and the Authentic Safari
extension, version 0.3.x and later"), and this paragraph after the Firefox one _(download)_:

> **Safari: the first run.** The Safari version doesn't carry the model either. The first time it runs, it downloads
> the model (about 1.1 GB) from huggingface.co, a fixed version of
> https://huggingface.co/mattneligeorge/authentic-v1-webgpu, and keeps it in Safari's cache. Like any download, this
> shows Hugging Face your IP address; its own privacy policy covers what it logs. The request carries no cookies, no
> text and nothing else about you. Later runs load the model from the cache and download nothing. Removing the app
> and the extension deletes it.

If the app carries the weights, the paragraph becomes one sentence: "The Safari version carries the model inside the
app and downloads nothing."

## Enrolling in the Apple Developer Program

- **Cost:** 99 USD a year, "or in local currency where available"
  ([What's included](https://developer.apple.com/programs/whats-included/),
  [Enroll](https://developer.apple.com/programs/enroll/)). Fee waivers are only for nonprofits, accredited
  educational institutions and government entities (same pages). A personal card must be your own
  ([Enrollment FAQ](https://developer.apple.com/support/enrollment/)).
- **Individual or organization:** an individual needs an Apple Account with two-factor authentication, must be of
  legal age, and enrolls under their legal name (the Apple Account's first and last name must be the legal name);
  Apple asks for an email, phone and address, and "P.O. boxes are not accepted"
  ([Enroll](https://developer.apple.com/programs/enroll/)). That address is for Apple; nothing on these pages says it
  is shown publicly. An organization must be a legal entity with a D-U-N-S Number and a website on its own domain
  (same page). You can enroll on the web or in the Apple Developer app
  ([Enrollment FAQ](https://developer.apple.com/support/enrollment/)). **Individual** fits here.
- **What the App Store shows:** for an individual, "Your name will be displayed as the seller name of your apps on the
  App Store" ([Enroll](https://developer.apple.com/programs/enroll/)); "your personal legal name will be listed as the
  seller" ([Enrollment FAQ](https://developer.apple.com/support/enrollment/)). For an organization, its legal entity
  name. So the product page will say the seller is Matt Neligeorge (the legal name on the account), with no address.
- **EU Digital Services Act: trader or not.** Every account must declare whether it is a trader, even one that
  doesn't distribute in the EU; App Store Connect asks at the first submission. A trader's address, phone number and
  email are published on the app's EU product pages. If you declare **"This is not a trader account"**, "You won't
  need to provide any contact information", and EU customers "will be informed that consumer rights stemming from
  applicable consumer protection laws won't apply" to contracts with you
  ([Manage EU DSA trader requirements](https://developer.apple.com/help/app-store-connect/manage-compliance-information/manage-european-union-digital-services-act-trader-requirements/)).
  Since 17 February 2025, apps without a declared status are removed from the EU App Store "until trader status is
  provided and verified, if necessary"
  ([Apple news, 16 January 2025](https://developer.apple.com/news/?id=einwn76m)). Neither page says a declared
  non-trader loses EU availability: the removal is for apps with no status, so a non-trader app stays on sale in the
  27 EU countries, with that consumer-rights notice.
  - **Deciding.** Apple: "You must assess whether you're a trader for EU law purposes" and "Apple can't determine
    whether you're a trader." Its factors: revenue from the app (in-app purchases, paid or ad-supported), commercial
    practices such as advertising, VAT registration, and whether the app is made "in connection with your trade,
    business, craft, or profession". "If you're a hobbyist and you developed your app with no intention of
    commercializing it, you may not be considered a trader." Apple adds that this is not legal advice (same page).
    Authentic is free, with no purchases, ads or revenue, and isn't sold as part of a business, which points to
    non-trader; the decision is the maintainer's.
  - **Where:** Business › Agreements › Compliance › Digital Services Act › Complete Compliance Requirements (Account
    Holder or Admin). It can also be set app by app, under the app's General › App Compliance (same page).
  - **If it ever had to be "trader":** an individual can show "Address or P.O. Box", with a document linking you to
    the P.O. Box (same page). The alternative to all of this is leaving the EU countries out of the app's
    availability.

Signing your own app outside the Mac App Store (Developer ID and notarization) is also possible
([Distributing your Safari web extension](https://developer.apple.com/documentation/safariservices/distributing-your-safari-web-extension)),
but it has no store page or automatic updates, so the Mac App Store is the plan.

## Checklist for Tuesday

1. **Install Xcode** from the Mac App Store, open it once, and let it install its components. Then
   `sudo xcode-select -s /Applications/Xcode.app` so `xcrun` finds the packager (this Mac uses the Command Line
   Tools today), and check: `xcrun safari-web-extension-packager --help`.
2. **Enroll** at https://developer.apple.com/programs/enroll/ as an individual, with the Apple Account (two-factor
   on) whose first and last name are your legal name. Pay the 99 USD. Wait for the confirmation email.
3. **Answer the DSA question** in App Store Connect (Business › Agreements › Compliance) once enrollment is active:
   "This is not a trader account", if you agree with the reasoning above.
4. **Get the extension:** the `authentic-safari-<version>.zip` from the version's GitHub pre-release (RELEASING.md:
   one version is one build), unzipped to a folder outside the repository, for example
   `~/code/authentic-safari/extension/`. If the release has no Safari zip, build `dist-safari/` at the release's tag
   (README, "Safari").
5. **Generate the Xcode project:**

   ```bash
   cd ~/code/authentic-safari && xcrun safari-web-extension-packager extension --macos-only --swift --copy-resources --app-name "Authentic" --bundle-identifier com.mattneligeorge.authentic --project-location .
   ```

   `--copy-resources` copies the files in, so the project doesn't depend on the folder you unzipped. Note any
   manifest keys the packager says Safari doesn't support. For the next version, replace the copied extension
   files in the project with the new release's.
6. **Edit the app in Xcode:** replace the template's text with the help screen above (with the privacy link). In the
   app target, set the deployment target to macOS 14: Safari 26, the oldest the extension takes, runs on macOS
   Sonoma 14 and later
   ([Safari 26.6 release notes](https://developer.apple.com/documentation/safari-release-notes/safari-26_6-release-notes)),
   and Safari 27, the current one that guideline 4.4.2 asks it to run on, on macOS Sequoia 15 and later
   ([Safari 27 release notes](https://developer.apple.com/documentation/safari-release-notes/safari-27-release-notes)).
   Set the category to Safari Extensions, the version to the extension's version and the build to 1. Add
   `ITSAppUsesNonExemptEncryption` = NO to the app's Info.plist: it uses only the system's HTTPS, which is exempt,
   and this skips the export question at each upload
   ([Complying with encryption export regulations](https://developer.apple.com/documentation/security/complying-with-encryption-export-regulations)).
7. **Sign:** in Signing & Capabilities, for both the app and the extension target, choose your team and "Automatically
   manage signing". Xcode registers the two bundle IDs.
8. **Test locally:** Product › Run. Open the app, turn the extension on in Safari's Settings › Extensions, and check
   that the extension works as `dist-safari/` does as a temporary extension: the download (or the bundled model), labels
   on Reddit or Medium, the popup, the options page. Remove any temporary copy of the extension first so Safari
   doesn't show two.
9. **Create the App Store Connect record** (Apps › + › New App) with the fields in "App Store Connect: the new app",
   then fill in App Information, the age rating, App Privacy ("Data Not Collected"), Pricing (Free), the version's
   text, keywords, URLs and the six screenshots.
10. **Upload:** in Xcode, Product › Archive, then in the Organizer, Distribute App › App Store Connect. The build
    appears in App Store Connect after processing; TestFlight lets you install that exact build on your Mac first.
11. **Submit:** on the version's page, choose the build, paste the review notes, and click Add for Review, then
    Submit. The status changes to In Review. Releasing on approval can be manual or automatic.

Afterward: add a Safari section to `store/stores.json` once there is a store URL (the release script submits only to
the stores it lists, and the Mac App Store stays a manual upload), and the App Store link to the site and the README.
