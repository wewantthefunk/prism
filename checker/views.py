import json
import logging

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_http_methods

from prism.detector import DEFAULT_DETECTOR, get_checker, get_detector_choices

logger = logging.getLogger(__name__)


def index(request):
    return render(
        request,
        "checker/index.html",
        {
            "detectors": get_detector_choices(),
            "default_detector": DEFAULT_DETECTOR,
        },
    )


@require_GET
def health(request):
    return JsonResponse({"status": "ok", "service": "prism"})


@require_http_methods(["GET", "POST"])
def analyze(request):
    if request.method == "GET":
        text = request.GET.get("text", "").strip()
        detector = request.GET.get("detector", "").strip()
    else:
        content_type = request.content_type or ""
        if "application/json" in content_type:
            try:
                payload = json.loads(request.body.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                return JsonResponse({"error": "Invalid JSON body."}, status=400)
            text = str(payload.get("text", "")).strip()
            detector = str(payload.get("detector", "")).strip()
        else:
            text = request.POST.get("text", "").strip()
            detector = request.POST.get("detector", "").strip()

    if not text:
        return JsonResponse({"error": "Missing required field: text."}, status=400)

    try:
        result = get_checker(detector or None).analyze_text(text)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        logger.exception("Analysis failed")
        return JsonResponse({"error": "Analysis failed."}, status=500)

    status = 400 if "error" in result else 200
    return JsonResponse(result, status=status)
