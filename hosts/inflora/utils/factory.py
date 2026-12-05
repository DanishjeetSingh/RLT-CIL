from methods.inflora import InfLoRA

def get_model(model_name, args):
    name = model_name.lower()
    options = {'inflora': InfLoRA}
    return options[name](args)
