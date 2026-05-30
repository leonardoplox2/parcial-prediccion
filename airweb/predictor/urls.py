from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('dengue/', views.dengue, name='dengue'),
    path('otra-enfermedad/', views.other_disease, name='other_disease'),
]