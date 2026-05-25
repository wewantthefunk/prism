import json
import logging

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_http_methods

from prism.detector import get_checker

logger = logging.getLogger(__name__)


def index(request):
    return render(request, "checker/index.html")


@require_GET
def health(request):
    return JsonResponse({"status": "ok", "service": "prism"})


@require_http_methods(["GET", "POST"])
def analyze(request):
    if request.method == "GET":
        text = request.GET.get("text", "").strip()
    else:
        content_type = request.content_type or ""
        if "application/json" in content_type:
            try:
                payload = json.loads(request.body.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                return JsonResponse({"error": "Invalid JSON body."}, status=400)
            text = str(payload.get("text", "")).strip()
        else:
            text = request.POST.get("text", "").strip()

    if not text:
        return JsonResponse({"error": "Missing required field: text."}, status=400)

    try:
        result = get_checker().analyze_text(text)
    except Exception:
        logger.exception("Analysis failed")
        return JsonResponse({"error": "Analysis failed."}, status=500)

    status = 400 if "error" in result else 200
    return JsonResponse(result, status=status)
