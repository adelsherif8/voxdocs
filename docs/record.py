import asyncio
from playwright.async_api import async_playwright
URL = "http://localhost:8094/"
OUT = "/Users/adel/Desktop/GHAI/voxdocs/docs/video"
NEWDOC = ("Our holiday hours: the office is closed December 24 through January 1. "
          "Support email is monitored once daily during that period, and normal "
          "9am to 6pm Eastern hours resume on January 2.")


async def q(page, text):
    await page.fill("#tin", text)
    await page.wait_for_timeout(400)
    await page.press("#tin", "Enter")
    await page.wait_for_timeout(6500)


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(viewport={"width": 1120, "height": 860},
                                  record_video_dir=OUT,
                                  record_video_size={"width": 1120, "height": 860},
                                  device_scale_factor=2)
        page = await ctx.new_page()
        try:
            await page.goto(URL); await page.wait_for_timeout(1400)
            await q(page, "What is your refund policy?")
            await q(page, "Is my data encrypted?")
            await q(page, "Do you have a mobile app for Android?")   # not-found guard
            # bring your own document, then ask about it
            await page.fill("#doctitle", "Holiday Hours")
            await page.fill("#doctext", NEWDOC)
            await page.wait_for_timeout(600)
            await page.click("text=Add to the set")
            await page.wait_for_timeout(1600)
            await q(page, "When are you closed for the holidays?")
            await page.wait_for_timeout(2500)
        finally:
            await ctx.close(); await b.close()
        print("recorded")

asyncio.run(main())
