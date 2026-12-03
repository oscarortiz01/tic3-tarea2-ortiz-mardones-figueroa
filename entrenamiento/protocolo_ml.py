"""Validación de entradas congeladas y particiones internas sin fuga."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from caracteristicas import validate_windows

PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT/'entrenamiento/dataset_preparado/parte_a_20261118'
CLASSES = ('caminar', 'trotar', 'correr', 'saltar', 'quieto')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def hash_inventory(root):
    root = Path(root).resolve()
    return {p.relative_to(root).as_posix(): sha(p)
            for p in sorted(root.rglob('*')) if p.is_file()}


def protected_hashes():
    return {f'{folder}/{name}': digest
            for folder in ('sensores', 'dataset_revisado', 'dataset_preparado/parte_a_20261118')
            for name, digest in hash_inventory(PROJECT/folder).items()}


def validate_split(train, test, subjects, sessions, labels, held_out=None):
    train, test = np.asarray(train), np.asarray(test)
    n = len(labels)
    if any(a.ndim != 1 or a.dtype.kind not in 'iu' or not len(a) for a in (train,test)):
        raise ValueError('Índices inválidos.')
    if any(len(set(a)) != len(a) or np.any(a<0) or np.any(a>=n) for a in (train,test)):
        raise ValueError('Índices duplicados o fuera del dataset.')
    if set(train)&set(test) or set(train)|set(test) != set(range(n)):
        raise ValueError('La partición debe ser disjunta y cubrir el dataset.')
    if set(sessions[train])&set(sessions[test]):
        raise ValueError('Fuga: una sesión aparece a ambos lados.')
    if set(labels[train]) != set(range(5)) or set(labels[test]) != set(range(5)):
        raise ValueError('Deben estar presentes las cinco clases en entrenamiento y prueba.')
    if held_out and (set(subjects[test]) != {held_out} or held_out in subjects[train]):
        raise ValueError('Fuga de sujeto reservado.')
    return train.astype(int), test.astype(int)


def load_snapshot():
    profile = json.loads((DATASET/'perfil.json').read_text())
    if (profile['input_columns'] != ['ax','ay','az'] or profile['fs_hz'] != 200
            or profile['range_g'] != 8 or profile['window_samples'] != 400
            or profile['step_samples'] != 200 or profile['gyroscope_used']):
        raise ValueError('Contrato del dataset incompatible.')
    if profile['class_map'] != {label:i for i,label in enumerate(CLASSES)}:
        raise ValueError('Mapa de clases incompatible.')
    for name,h in profile['files_sha256'].items():
        if sha(DATASET/name) != h:
            raise ValueError('Dataset preparado alterado: '+name)
    rev_base = PROJECT/'sensores/revisiones' if (PROJECT/'sensores/revisiones').exists() else PROJECT/'dataset_revisado'
    for subject,h in profile['review_manifest_sha256'].items():
        if sha(rev_base/subject/'revision.json') != h:
            raise ValueError('Revisión alterada: '+subject)
    with np.load(DATASET/'ventanas_acelerometro.npz', allow_pickle=False) as stored:
        x, raw_labels, subjects, sessions = (stored[key].copy() for key in ('X','labels','subjects','sessions'))
    validate_windows(x)
    if list(x.shape) != profile['shape'] or len(set(raw_labels)-set(CLASSES)):
        raise ValueError('Forma o etiquetas incompatibles.')
    y = np.asarray([profile['class_map'][str(label)] for label in raw_labels])
    with (DATASET/'indice_ventanas.csv').open(newline='') as f:
        index = list(csv.DictReader(f))
    if not len(index)==len(y)==len(subjects)==len(sessions):
        raise ValueError('Longitudes incompatibles.')
    for i,row in enumerate(index):
        if (int(row['index'])!=i or row['subject']!=subjects[i] or row['label']!=raw_labels[i]
                or row['session_id']!=sessions[i] or int(row['last_sample_id'])-int(row['first_sample_id'])!=399):
            raise ValueError('Índice sin correspondencia: '+str(i))
    for session in np.unique(sessions):
        mask = sessions==session
        if len(set(subjects[mask]))!=1 or len(set(y[mask]))!=1:
            raise ValueError('Una sesión mezcla identidades o actividades.')
    plan = json.loads((DATASET/'particiones.json').read_text())
    folds = [('azar_sesion',plan['random_grouped_by_session'])]
    loso = plan['leave_one_subject_out']
    if sorted(item['held_out_subject'] for item in loso)!=['S01','S02','S03']:
        raise ValueError('Se requieren las tres particiones por sujeto existentes.')
    folds += [('sujeto_'+f['held_out_subject'], f) for f in loso]
    for name,fold in folds:
        train,test = validate_split(fold['train_indices'],fold['test_indices'],subjects,sessions,y,fold.get('held_out_subject'))
        for key,actual in (('train_sessions',sessions[train]),('test_sessions',sessions[test]),
                           ('train_subjects',subjects[train]),('test_subjects',subjects[test])):
            if sorted(fold[key])!=sorted(set(actual)):
                raise ValueError('Manifiesto de partición incoherente: '+name+'/'+key)
    return x,y,subjects,sessions,index,plan,folds


def inner_folds(train, y, subjects, sessions, held_out, seed):
    """Devuelve índices locales a train; usa únicamente metadatos de train."""
    yt,people,groups = y[train],subjects[train],sessions[train]
    if held_out:
        validations = [np.flatnonzero(people==p) for p in np.unique(people)]
    else:
        class_groups = [np.unique(groups[yt==label]) for label in range(5)]
        n_splits = min(3, min(map(len,class_groups)))
        if n_splits<2:
            raise ValueError('No hay dos sesiones de entrenamiento por clase para validar sin fuga.')
        assigned = [[] for _ in range(n_splits)]
        rng = np.random.default_rng(seed)
        for candidates in class_groups:
            loads = np.zeros(n_splits,dtype=int)
            for sid in rng.permutation(candidates):
                fold = int(loads.argmin())
                assigned[fold].append(sid)
                loads[fold] += np.count_nonzero(groups==sid)
        validations = [np.flatnonzero(np.isin(groups, chosen)) for chosen in assigned]
    result = []
    for validation in validations:
        fitting = np.setdiff1d(np.arange(len(train)),validation)
        if (not len(fitting) or not len(validation) or set(groups[fitting])&set(groups[validation])
                or set(yt[fitting])!=set(range(5)) or set(yt[validation])!=set(range(5))):
            raise ValueError('Validación interna no válida.')
        if held_out and set(people[fitting])&set(people[validation]):
            raise ValueError('Fuga por sujeto en validación interna.')
        result.append((fitting,validation))
    if sorted(np.concatenate([v for _,v in result]).tolist())!=list(range(len(train))):
        raise ValueError('Validación interna incompleta o repetida.')
    return result
