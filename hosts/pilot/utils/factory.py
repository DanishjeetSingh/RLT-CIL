def get_model(model_name, args):
    name = model_name.lower()
    if name == "l2p":
        from models.l2p import Learner
    elif name == "dualprompt":
        from models.dualprompt import Learner
    elif name == "coda_prompt":
        from models.coda_prompt import Learner
    else:
        raise NotImplementedError("Unknown model {}.".format(model_name))
    return Learner(args)
