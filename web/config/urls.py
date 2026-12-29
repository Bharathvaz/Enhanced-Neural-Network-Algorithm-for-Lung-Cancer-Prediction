from django.urls import path

from detector.views import home

urlpatterns = [path("", home, name="home")]
