(() => {
  const catalog = document.getElementById('model-catalog');
  if (!catalog) return;
  const form = catalog.querySelector('form');
  const table = catalog.querySelector('table');
  const {model, sort, weights, signal} = form.elements;
  const filters = [...form.querySelectorAll('.filters select')];
  form.querySelector('.views').after(catalog.querySelector('.guide'));
  const fields = ['signal', ...filters.map(f => f.name)];
  const rows = [...table.tBodies].map(body => ({
    body, name: body.querySelector('a').textContent,
    terms: (body.textContent + ' ' + body.dataset.arch).toLowerCase(),
    values: Object.fromEntries(fields.map(key =>
      [key, body.dataset[key].split(/,\s*/)]))
  }));
  for (const field of filters) {
    const options = new Set(rows.flatMap(row => row.values[field.name]));
    for (const value of [...options].sort()) field.add(new Option(value, value));
  }

  function apply() {
    const terms = model.value.trim().toLowerCase().split(/\s+/);
    let count = 0;
    for (const row of rows) {
      row.body.hidden = !terms.every(term => row.terms.includes(term)) ||
        (signal.value && !row.values.signal.includes(signal.value)) ||
        filters.some(f => f.value && !row.values[f.name].includes(f.value)) ||
        (weights.checked && !row.body.querySelector('td a'));
      if (!row.body.hidden) count++;
    }
    form.querySelector('output').value = count + (count === 1 ? ' model' : ' models');
    form.querySelector('button').hidden = !model.value && !signal.value && !weights.checked &&
      !filters.some(f => f.value) && sort.value === 'name';
    catalog.querySelector('p').hidden = count !== 0;
    table.hidden = count === 0;
  }

  function order() {
    const key = sort.value === 'large' ? 'count' : sort.value;
    const direction = ['count', 'rate'].includes(sort.value) ? 1 : -1;
    const value = row => Number(row.body.dataset[key] || -1);
    rows.sort((a, b) => direction * (value(a) - value(b)) || a.name.localeCompare(b.name));
    table.append(...rows.map(row => row.body));
  }
  model.value = new URLSearchParams(location.search).get('model') || '';
  form.onsubmit = event => event.preventDefault();
  form.oninput = apply;
  sort.onchange = order;
  form.onreset = () => setTimeout(() => { order(); apply(); model.focus(); });
  form.hidden = false;
  apply();
})();
