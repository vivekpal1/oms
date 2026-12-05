"""Single read-only Tinker availability probe; exit zero only on HTTP 200."""

import os
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/api/v1/get_server_capabilities"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        print("TINKER_API_KEY is not set")
        return 1
    request = Request(URL, headers={"X-API-Key": key})
    try:
        with build_opener(NoRedirect).open(request, timeout=15) as response:
            status = response.status
    except HTTPError as error:
        status = error.code
    except (URLError, TimeoutError):
        print("Tinker get_server_capabilities: connection failed")
        return 1
    print(f"Tinker get_server_capabilities: HTTP {status}")
    return int(status != 200)


if __name__ == "__main__":
    raise SystemExit(main())
