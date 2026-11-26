from django.shortcuts import render
from .forms import ReflectionForm
from .services.rag_service import process_user_input

def home_view(request):
    if request.method == "POST":
        form = ReflectionForm(request.POST)
        if form.is_valid():
            user_text = form.cleaned_data['user_input']
            
            # Generate the structured reflection using the RAG Orchestrator
            result = process_user_input(user_text)
            
            # Safety: handle if result is somehow still a string (backward compat)
            if isinstance(result, str):
                result = {
                    "psychology": "",
                    "philosophy": result,
                    "story": "",
                    "reflection": "",
                    "is_fallback": True
                }
            
            return render(request, "reflections/result.html", {
                "input": user_text,
                "sections": result,
                "is_fallback": result.get("is_fallback", False)
            })
    else:
        form = ReflectionForm()
        
    return render(request, 'reflections/home.html', {'form': form})
