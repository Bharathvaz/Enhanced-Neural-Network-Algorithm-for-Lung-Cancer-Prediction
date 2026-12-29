import base64

from django.shortcuts import render

from lungcancer import predict
from lungcancer.models import NAMES

from .forms import ScanForm


def home(request):
    """Show the form and, after an upload, the scores. The image stays in memory and is not saved."""
    form = ScanForm(request.POST or None, request.FILES or None)
    context = {"form": form, "trained": predict.trained()}
    if request.method == "POST" and form.is_valid():
        name, image = form.cleaned_data["algorithm"], form.cleaned_data["image"].read()
        if name not in context["trained"]:
            form.add_error("algorithm", f"{NAMES[name]} is not trained yet. Run the training step in the README.")
        else:
            try:
                scores = predict.predict(image, name)
                kind = "png" if image.startswith(b"\x89PNG") else "jpeg"
                context.update(scores=[(label, round(score * 100, 1)) for label, score in scores], algorithm=NAMES[name],
                               preview=f"data:image/{kind};base64,{base64.b64encode(image).decode()}")
            except ValueError as problem:
                form.add_error("image", str(problem))
    return render(request, "detector/home.html", context)
