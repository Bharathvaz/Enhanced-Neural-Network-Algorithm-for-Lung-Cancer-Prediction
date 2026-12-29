from django import forms

from lungcancer.models import NAMES

LIMIT_MB = 5


class ScanForm(forms.Form):
    image = forms.FileField(label="CT image", widget=forms.FileInput(attrs={"accept": "image/png,image/jpeg"}))
    algorithm = forms.ChoiceField(label="Algorithm", choices=list(NAMES.items()), initial="mobilenetv2")

    def clean_image(self):
        image = self.cleaned_data["image"]
        if image.size > LIMIT_MB * 1024 * 1024:
            raise forms.ValidationError(f"Choose an image smaller than {LIMIT_MB} MB.")
        start = image.read(8)
        image.seek(0)
        if not (start.startswith(b"\x89PNG") or start.startswith(b"\xff\xd8\xff")):
            raise forms.ValidationError("Choose a PNG or JPEG image.")
        return image
