"""Nombres de presentación; las etiquetas persistidas siguen en minúsculas."""


def activity_name(label):
    return label[:1].upper() + label[1:]
