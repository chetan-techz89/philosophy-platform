from django import forms

class ReflectionForm(forms.Form):
    user_input = forms.CharField(
        widget=forms.Textarea(attrs={
            'placeholder': 'What is weighing on your mind today?',
            'rows': 8,
            'class': 'reflection-input'
        }),
        min_length=20,
        label=''
    )
