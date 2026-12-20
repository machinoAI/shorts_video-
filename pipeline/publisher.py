"""
The Model Verse — Autonomous YouTube Shorts Publisher CLI
Uploads rendered chalkboard animations directly to YouTube Shorts via YouTube Data API v3.
Features:
  1. OAuth2 credential management with automatic token refresh
  2. Viral, SEO-optimized title, description, chapter timestamps, and tags
  3. Interactive/dry-run modes and privacy status controls (unlisted, public, private)
  4. Auto-posted pinned engagement comment to drive algorithm retention
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from pipeline.config import (
    YOUTUBE_CLIENT_SECRETS_PATH,
    YOUTUBE_TOKEN_PATH,
    YOUTUBE_DEFAULT_CATEGORY,
    resolve_track,
    TRACK_METADATA,
    TRACK_ACADEMIC,
    TRACK_TECH_NEWS,
    TRACK_DEVELOPER_PERKS,
    CHANNEL_NAME,
    CHANNEL_HANDLE,
    CHANNEL_URL,
    CHANNEL_WEBSITE,
    CHANNEL_TAGLINE,
)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
    "https://www.googleapis.com/auth/youtube"
]

def get_authenticated_service(
    client_secrets_file: str = YOUTUBE_CLIENT_SECRETS_PATH,
    token_file: str = YOUTUBE_TOKEN_PATH,
    interactive: bool = True
):
    """Authenticates and returns an authorized YouTube API service object."""
    from googleapiclient.discovery import build
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if os.path.exists(token_file):
        try:
            creds = Credentials.from_authorized_user_file(token_file, SCOPES)
        except Exception as e:
            print(f"⚠️ Warning: Could not load existing token file ({e}). Re-authenticating...")

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                print("🔄 Refreshing expired YouTube OAuth token...")
                creds.refresh(Request())
                with open(token_file, "w", encoding="utf-8") as f:
                    f.write(creds.to_json())
            except Exception as e:
                print(f"⚠️ Token refresh failed: {e}. Starting fresh authentication flow...")
                creds = None

        if not creds:
            if not interactive:
                raise RuntimeError("Non-interactive mode: YouTube credentials not available or expired.")

            # Check if running in a headless or CI environment
            is_headless = (
                os.environ.get("CI") == "true" or
                os.environ.get("GITHUB_ACTIONS") == "true" or
                (not os.environ.get("DISPLAY") and sys.platform.startswith("linux"))
            )
            if is_headless:
                raise RuntimeError(
                    f"❌ YouTube OAuth token expired or missing in headless CI environment.\n"
                    f"Cannot open local browser for interactive login on GitHub Actions.\n"
                    f"Please re-authenticate locally and update the YOUTUBE_TOKEN_JSON_BASE64 repository secret:\n"
                    f"  cat pipeline/youtube_token.json | base64 | pbcopy"
                )

            if not os.path.exists(client_secrets_file):
                raise FileNotFoundError(
                    f"❌ YouTube client secrets file not found at: {client_secrets_file}\n\n"
                    f"To enable YouTube uploads:\n"
                    f"  1. Go to Google Cloud Console (https://console.cloud.google.com)\n"
                    f"  2. Enable the 'YouTube Data API v3'\n"
                    f"  3. Create an OAuth 2.0 Client ID (Application type: 'Desktop app')\n"
                    f"  4. Download the JSON and save it as: {client_secrets_file}\n"
                    f"  (Or test metadata generation with --dry-run)"
                )

            print(f"🔐 Starting OAuth 2.0 browser authorization using {client_secrets_file}...")
            flow = InstalledAppFlow.from_client_secrets_file(client_secrets_file, SCOPES)
            try:
                creds = flow.run_local_server(port=0, prompt="consent")
            except Exception:
                creds = flow.run_local_server(port=8080, prompt="consent")

            # Persist token for future headless runs
            os.makedirs(os.path.dirname(os.path.abspath(token_file)), exist_ok=True)
            with open(token_file, "w", encoding="utf-8") as f:
                f.write(creds.to_json())
            print(f"✅ Credentials saved to {token_file}")

    return build("youtube", "v3", credentials=creds)


def _spec_duration_seconds(spec: Dict[str, Any]) -> float:
    ends = [float(b.get("end", 0) or 0) for b in spec.get("beats", []) or [] if isinstance(b, dict)]
    return max(ends) if ends else 0.0


def generate_shorts_metadata(spec: Dict[str, Any], video_path: str) -> Dict[str, Any]:
    """
    Title, description, hashtags, tags and pinned comment for one upload.

    All packaging decisions live in pipeline/packaging.py (grounded, de-duplicated against
    published titles, platform hashtag limits). This function adds the track-specific
    source block, provenance fields and the mobile title lint.
    """
    from pipeline import shorts_packaging as packaging

    title_raw = spec.get("title", "AI Architecture Deep Dive")
    track = resolve_track(spec.get("category") or spec.get("metadata", {}).get("category", ""))
    track_meta = TRACK_METADATA.get(track, TRACK_METADATA[TRACK_ACADEMIC])

    # 1. Title: best grounded, non-duplicate candidate (scriptwriter's packaging first).
    choice = packaging.choose_title(spec)
    title = choice["title"]
    if spec.get("language") in ("hi", "hindi") and "(Hindi)" not in title and len(title) + 8 <= packaging.TITLE_MAX_CHARS:
        title = f"{title} (Hindi)"

    title_lint_report = None
    try:
        from pipeline.youtube_publisher import lint_title, optimize_title_for_mobile
        title_lint_report = lint_title(title)
        if not title_lint_report["passed"]:
            title = optimize_title_for_mobile(title, max_chars=packaging.TITLE_MAX_CHARS)
            title_lint_report = lint_title(title)
        print(f"📱 [Mobile Title Lint] ({title_lint_report['chars']} chars, score {title_lint_report['score']}/100): \"{title}\"")
    except Exception:
        title = title[: packaging.TITLE_MAX_CHARS]

    # 2. Source block (explicit provenance only; never a placeholder URL).
    source_url = spec.get("canonical_url") or spec.get("metadata", {}).get("canonical_url")
    provider = spec.get("source_provider") or spec.get("provider") or spec.get("metadata", {}).get("provider")
    model = spec.get("model_name") or spec.get("metadata", {}).get("model_name")
    source_block = None
    if track == TRACK_TECH_NEWS:
        lines = [f"📰 Source: {title_raw}"]
        if provider:
            lines.append(f"Published by {provider}")
        if model and model not in title_raw:
            lines.append(f"Model: {model}")
        if source_url:
            lines.append(source_url)
        source_block = "\n".join(lines)
    elif track == TRACK_DEVELOPER_PERKS:
        perk_url = spec.get("claim_url") or source_url or spec.get("metadata", {}).get("claim_url")
        source_block = f"🎁 Program: {title_raw}" + (f"\nHow to apply: {perk_url}" if perk_url else "")

    # 3. Hashtags (3 shown by the title, most specific first) and search tags.
    hashtags = packaging.hashtags_for(spec, "youtube")
    duration = _spec_duration_seconds(spec)
    chapters = None
    if duration > 180:  # chapters are not shown on Shorts; only long uploads get them
        rows = []
        for b in spec.get("beats", []) or []:
            label = b.get("chapter_title") or (b.get("visual_blueprint") or {}).get("title") or b.get("text", "")[:32]
            start = float(b.get("start", 0.0) or 0.0)
            rows.append(f"{int(start // 60)}:{int(start % 60):02d} {str(label).strip().title()[:40]}")
        chapters = "\n".join(rows)
    description = packaging.build_description(
        spec, title, hashtags,
        channel={"url": CHANNEL_URL, "handle": CHANNEL_HANDLE, "name": CHANNEL_NAME},
        source_block=source_block, chapters=chapters,
    )

    tags = packaging.youtube_tags(spec, title)
    subj = packaging.subject_name(spec)
    brand = subj.split()[0] if len(subj.split()) > 1 else None
    if brand and len(brand) >= 3 and brand[0].isupper() and brand not in tags:
        tags.insert(1, brand)
    for t in track_meta.get("default_tags", []):
        if t != "Shorts" and t not in tags and len(tags) < 25:
            tags.append(t)

    pinned = packaging.pinned_comment(spec, fallback=track_meta.get("pinned_comment"))

    result = {
        "title": title,
        "description": description,
        "tags": tags,
        "hashtags": hashtags,
        "category_id": YOUTUBE_DEFAULT_CATEGORY,
        "pinned_comment": pinned,
        "privacy_status": "unlisted",
        "language": spec.get("language", "en"),
        "title_lint": title_lint_report,
        "title_candidates": choice.get("ranked", []),
    }
    if source_url:
        result["source_url"] = source_url
    if provider:
        result["provider"] = provider
    if model:
        result["model"] = model
    if spec.get("tts_provider"):
        result["tts_provider"] = spec["tts_provider"]
    return result


def upload_short(
    video_path: str,
    metadata: Dict[str, Any],
    privacy_status: str = "unlisted",
    post_comment: bool = True
) -> Dict[str, Any]:
    """Uploads video to YouTube Shorts using resumable upload and optionally pins a comment."""
    from googleapiclient.http import MediaFileUpload
    from googleapiclient.errors import HttpError

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    print("\n=======================================================")
    print("🚀 THE MODEL VERSE — YOUTUBE SHORTS PUBLISHER")
    print("=======================================================\n")
    print(f"🎬 Video: {video_path}")
    print(f"🎯 Title: {metadata['title']}")
    print(f"🔒 Privacy: {privacy_status.upper()}")
    print(f"🏷️ Tags: {', '.join(metadata['tags'][:6])}...")

    youtube = get_authenticated_service()

    body = {
        "snippet": {
            "title": metadata["title"],
            "description": metadata["description"],
            "tags": metadata["tags"],
            "categoryId": metadata.get("category_id", YOUTUBE_DEFAULT_CATEGORY),
            "defaultLanguage": "hi" if metadata.get("language") in ("hi", "hindi") else "en",
            "defaultAudioLanguage": "hi" if metadata.get("language") in ("hi", "hindi") else "en"
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
            "embeddable": True,
            "license": "youtube"
        }
    }

    media = MediaFileUpload(
        video_path,
        mimetype="video/mp4",
        chunksize=1024 * 1024 * 2,  # 2MB chunks
        resumable=True
    )

    request = youtube.videos().insert(
        part=",".join(body.keys()),
        body=body,
        media_body=media
    )

    print("\n📤 Uploading to YouTube (resumable chunks)...")
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            print(f"   ⏳ Upload Progress: {pct}% complete...")

    video_id = response.get("id")
    shorts_url = f"https://youtube.com/shorts/{video_id}"
    studio_url = f"https://studio.youtube.com/video/{video_id}/edit"

    print("\n=======================================================")
    print("🎉 YOUTUBE SHORTS UPLOAD SUCCESSFUL!")
    print(f"🆔 Video ID: {video_id}")
    print(f"📱 Shorts URL: {shorts_url}")
    print(f"🛠️ Studio URL: {studio_url}")
    print("=======================================================\n")

    # Set Custom High-CTR Thumbnail Poster if available
    try:
        from pipeline.thumbnail_generator import THUMBNAILS_DIR
        stem = Path(video_path).stem.replace('final_', '')
        stem_clean = (
            stem.replace('_architecture_breakdown', '')
            .replace('_mechanism_deepdive', '')
            .replace('_model_showdown', '')
            .replace('_benchmark_news', '')
        )
        poster_cands = [
            THUMBNAILS_DIR / f"{stem_clean}_poster.png",
            THUMBNAILS_DIR / f"{stem_clean}_poster.jpg",
            THUMBNAILS_DIR / f"{stem}_poster.png",
            THUMBNAILS_DIR / f"{stem}_poster.jpg",
        ]
        for p in sorted(THUMBNAILS_DIR.glob("*_poster.png")):
            if any(part in p.name for part in stem_clean.split("_") if len(part) >= 4):
                poster_cands.append(p)
        for p in sorted(THUMBNAILS_DIR.glob("*_poster.jpg")):
            if any(part in p.name for part in stem_clean.split("_") if len(part) >= 4):
                poster_cands.append(p)

        thumbnail_set = False
        poster_to_upload = next((p for p in poster_cands if p.exists()), None)
        if poster_to_upload:
            print(f"🖼️ Uploading custom high-CTR poster: {poster_to_upload.name}...")
            mime = "image/jpeg" if poster_to_upload.suffix == ".jpg" else "image/png"
            try:
                youtube.thumbnails().set(
                    videoId=video_id,
                    media_body=MediaFileUpload(str(poster_to_upload), mimetype=mime)
                ).execute()
                print("✅ Custom poster thumbnail set successfully!")
                thumbnail_set = True
            except Exception as e_thumb:
                err_str = str(e_thumb)
                if "permissions" in err_str or "forbidden" in err_str.lower():
                    print("\n" + "=" * 60)
                    print("💡 THUMBNAIL PERMISSION NOTICE:")
                    print("   YouTube API rejected custom thumbnail because 'Intermediate Features'")
                    print("   (Phone Number Verification) are not enabled on this channel.")
                    print("   To enable custom thumbnails across your channel:")
                    print("   1. Visit: https://studio.youtube.com")
                    print("   2. Go to: Settings ⚙️ -> Channel -> Feature eligibility")
                    print("   3. Under 'Intermediate features', click 'Verify phone number'.")
                    print(f"   In the meantime, the high-CTR poster is saved at:\n   {poster_to_upload}")
                    print("=" * 60 + "\n")
                else:
                    print(f"⚠️ Could not set custom thumbnail: {e_thumb}")
    except Exception as e:
        print(f"⚠️ Could not set custom thumbnail: {e}")

    # Post Pinned Engagement Comment
    if post_comment and metadata.get("pinned_comment"):
        try:
            print("💬 Posting engagement comment...")
            comment_body = {
                "snippet": {
                    "videoId": video_id,
                    "topLevelComment": {
                        "snippet": {
                            "textOriginal": metadata["pinned_comment"]
                        }
                    }
                }
            }
            comment_resp = youtube.commentThreads().insert(
                part="snippet",
                body=comment_body
            ).execute()
            print("✅ Comment posted successfully.")
        except Exception as e:
            print(f"⚠️ Could not post comment automatically: {e}")

    return {
        "video_id": video_id,
        "shorts_url": shorts_url,
        "studio_url": studio_url,
        "title": metadata["title"],
        "poster_path": str(poster_to_upload) if poster_to_upload else None,
        "custom_thumbnail_set": thumbnail_set
    }


def main():
    parser = argparse.ArgumentParser(description="The Model Verse — Autonomous YouTube Shorts Publisher CLI")
    parser.add_argument("--video", help="Path to rendered MP4 video")
    parser.add_argument("--spec", help="Path to spec JSON template with metadata & chapters")
    parser.add_argument("--title", help="Optional title override")
    parser.add_argument("--privacy", choices=["unlisted", "public", "private"], default="unlisted", help="Upload privacy status (default: unlisted)")
    parser.add_argument("--instagram", action="store_true", help="Also publish as Instagram Reel via Meta Graph API")
    parser.add_argument("--x", "--twitter", dest="publish_x", action="store_true", help="Also publish as 4-tweet video thread to X (Twitter)")
    parser.add_argument("--linkedin", action="store_true", help="Also publish as video post to LinkedIn")
    parser.add_argument("--dry-run", action="store_true", help="Print generated metadata, title, description, and tags without uploading")

    parser.add_argument("--auth-only", "--setup-oauth", dest="setup_oauth", action="store_true", help="Run interactive OAuth2 flow, verify channel, and display GitHub secrets instructions")
    args = parser.parse_args()

    if args.setup_oauth:
        import base64
        print(f"🔐 Authenticating with YouTube Data API for channel '{CHANNEL_NAME}'...")
        service = get_authenticated_service(interactive=True)
        try:
            ch_resp = service.channels().list(part="snippet,statistics", mine=True).execute()
            items = ch_resp.get("items", [])
            if items:
                channel = items[0]
                ch_title = channel.get("snippet", {}).get("title", "Unknown")
                ch_id = channel.get("id", "Unknown")
                ch_subs = channel.get("statistics", {}).get("subscriberCount", "N/A")
                print("\n=======================================================")
                print(f"🎉 Successfully authenticated YouTube channel!")
                print(f"   Channel Title: {ch_title}")
                print(f"   Channel ID:    {ch_id}")
                print(f"   Subscribers:   {ch_subs}")
                print(f"   Target Handle: {CHANNEL_HANDLE}")
                print("=======================================================")
            else:
                print("⚠️ Authenticated successfully, but no YouTube channel found for this Google account.")
        except Exception as e_verify:
            print(f"⚠️ Channel verification warning: {e_verify}")

        print(f"\n✅ OAuth2 token saved to: {YOUTUBE_TOKEN_PATH}")
        print("\n📋 GITHUB ACTIONS SECRETS (Base64 Encoded):")
        print("To enable autonomous production on GitHub Actions, copy these repository secrets:")

        if os.path.exists(YOUTUBE_CLIENT_SECRETS_PATH):
            with open(YOUTUBE_CLIENT_SECRETS_PATH, "rb") as f_cs:
                cs_b64 = base64.b64encode(f_cs.read()).decode("utf-8")
            print(f"\n1. Secret name: YOUTUBE_CLIENT_SECRETS_BASE64\n{cs_b64}")

        if os.path.exists(YOUTUBE_TOKEN_PATH):
            with open(YOUTUBE_TOKEN_PATH, "rb") as f_tok:
                tok_b64 = base64.b64encode(f_tok.read()).decode("utf-8")
            print(f"\n2. Secret name: YOUTUBE_TOKEN_JSON_BASE64\n{tok_b64}")

        print("\n=======================================================\n")
        return

    spec = {}
    if args.spec and os.path.exists(args.spec):
        with open(args.spec, "r", encoding="utf-8") as f:
            spec = json.load(f)
    elif args.video:
        # Attempt to find matching spec in pipeline/templates/
        v_stem = Path(args.video).stem.replace("final_", "").lower()
        templates_dir = PROJECT_ROOT / "pipeline" / "templates"
        for p in templates_dir.glob("*.json"):
            if p.stem.lower() in v_stem or v_stem in p.stem.lower():
                with open(p, "r", encoding="utf-8") as f:
                    spec = json.load(f)
                    print(f"📄 Inferred spec from template: {p.name}")
                    break

    if not spec:
        spec = {
            "title": args.title or "Frontier AI Architecture Deep Dive",
            "category": "architecture_breakdown",
            "id": Path(args.video).stem if args.video else "ai_short",
            "beats": []
        }

    if args.title:
        spec["title"] = args.title

    video_path = args.video or "final_deepseek-v3_architecture_breakdown.mp4"
    metadata = generate_shorts_metadata(spec, video_path)

    if args.dry_run or not args.video:
        print("\n=======================================================")
        print("🔍 YOUTUBE SHORTS METADATA PREVIEW (DRY-RUN)")
        print("=======================================================")
        print(f"🎯 TITLE ({len(metadata['title'])} chars):\n{metadata['title']}\n")
        print(f"📝 DESCRIPTION:\n{metadata['description']}\n")
        print(f"🏷️ TAGS ({len(metadata['tags'])}):\n{', '.join(metadata['tags'])}\n")
        print(f"💬 PINNED COMMENT:\n{metadata['pinned_comment']}\n")
        print(f"🔒 PRIVACY STATUS: {args.privacy.upper()}")
        print("=======================================================\n")

        if args.instagram:
            from pipeline.instagram_caption_generator import generate_instagram_post, format_full_caption_with_hashtags
            ig_post = generate_instagram_post(spec)
            print("=======================================================")
            print("🔍 INSTAGRAM REELS PREVIEW (DRY-RUN)")
            print("=======================================================")
            print(f"🪝 HOOK:\n{ig_post['hook']}\n")
            print(f"📝 CAPTION:\n{format_full_caption_with_hashtags(ig_post)}\n")
            print(f"💬 FIRST COMMENT:\n{ig_post['first_comment']}\n")
            print("=======================================================\n")

        if args.publish_x:
            from pipeline.x_thread_generator import generate_x_thread, calculate_tweet_length
            x_tweets = generate_x_thread(spec)
            print("=======================================================")
            print("🔍 X (TWITTER) THREAD PREVIEW (DRY-RUN)")
            print("=======================================================")
            for i, tw in enumerate(x_tweets, 1):
                eff_len = calculate_tweet_length(tw)
                attached = " [📹 Attached Video]" if i == 1 else ""
                print(f"\n--- TWEET {i}/4 ({eff_len}/280 chars){attached} ---")
                print(tw)
            print("\n=======================================================\n")

        if args.linkedin:
            from pipeline.linkedin_copy_generator import generate_linkedin_post
            li_post = generate_linkedin_post(spec)
            print("=======================================================")
            print("🔍 LINKEDIN POST PREVIEW (DRY-RUN)")
            print("=======================================================")
            print(f"🪝 HOOK:\n{li_post['hook']}\n")
            print(f"📝 COMMENTARY:\n{li_post['commentary']}\n")
            print(f"💬 FIRST COMMENT (WITH EXTERNAL LINKS):\n{li_post['first_comment']}\n")
            print("=======================================================\n")

        if not args.video:
            print("💡 Tip: Provide --video <path.mp4> to execute live upload.")
        return

    upload_short(video_path, metadata, privacy_status=args.privacy)

    if args.instagram:
        from pipeline.instagram_caption_generator import generate_instagram_post
        from pipeline.instagram_publisher import instagram_publisher
        print("\n📸 Cross-posting to Instagram Reels...")
        ig_post_data = generate_instagram_post(spec)
        try:
            instagram_publisher.publish_reel(video_path, ig_post_data)
        except Exception as e_ig:
            print(f"⚠️ Instagram publication skipped or failed: {e_ig}")

    if args.publish_x:
        from pipeline.x_publisher import x_publisher
        print("\n🧵 Cross-posting to X (Twitter) as a 4-tweet video thread...")
        try:
            x_publisher.publish_video_thread(video_path, spec)
        except Exception as e_x:
            print(f"⚠️ X publication skipped or failed: {e_x}")

    if args.linkedin:
        from pipeline.linkedin_publisher import linkedin_publisher
        print("\n💼 Cross-posting to LinkedIn...")
        try:
            linkedin_publisher.publish_video(video_path, spec)
        except Exception as e_li:
            print(f"⚠️ LinkedIn publication skipped or failed: {e_li}")




if __name__ == "__main__":
    main()
