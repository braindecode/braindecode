(() => {
  const catalog = document.getElementById('model-catalog');
  if (!catalog) return;
  const form = catalog.querySelector('form');
  const table = catalog.querySelector('table');
  const rows = Array.from(table.tBodies);
  const search = form.elements.model;
  const sort = form.elements.sort;
  const filters = Array.from(form.querySelectorAll('select')).filter(f => f !== sort);
  const toggle = form.querySelector('.mc-toggle');
  toggle.addEventListener('click', () => {
    toggle.setAttribute('aria-expanded', String(toggle.getAttribute('aria-expanded') !== 'true'));
  });
  const params = new URLSearchParams(location.search);
  const entries = rows.map(body => {
    const [row, details] = body.rows;
    const button = row.querySelector('button');
    button.hidden = false;
    const expand = open => {
      details.hidden = !open;
      button.setAttribute('aria-expanded', String(open));
    };
    expand(false);
    button.addEventListener('click', () => expand(details.hidden));
    const values = {Task: body.dataset.task.split(/,\s*/)};
    for (const cell of row.querySelectorAll('td[data-label]')) {
      values[cell.dataset.label] = Array.from(cell.children, el => el.textContent);
    }
    const name = row.cells[0].textContent;
    const keywords = [name, ...Object.values(values).flat(), body.dataset.rate,
      details.querySelector('code').textContent].join(' ').toLowerCase();
    return {body, name, values, keywords};
  });
  for (const filter of filters) {
    const options = new Set(entries.flatMap(entry => entry.values[filter.name]));
    for (const option of [...options].sort()) filter.add(new Option(option, option));
  }
  function apply() {
    const terms = search.value.trim().toLowerCase().split(/\s+/);
    let count = 0;
    for (const entry of entries) {
      const matches = terms.every(term => entry.keywords.includes(term)) &&
        filters.every(f => !f.value || entry.values[f.name].includes(f.value));
      entry.body.hidden = !matches;
      if (matches) count++;
    }
    const active = filters.filter(f => f.value).length;
    toggle.textContent = active ? 'Filters (' + active + ')' : 'Filters';
    form.querySelector('output').value = count + ' of ' + rows.length + ' models';
    catalog.querySelector('p').hidden = count !== 0;
    table.hidden = count === 0;
  }
  function order() {
    const byName = (a, b) => a.name.localeCompare(b.name);
    const key = sort.value === 'rate' ? 'rate' : 'count';
    const direction = sort.value === 'large' ? -1 : 1;
    entries.sort(sort.value === 'name' ? byName : (a, b) =>
      direction * (parseFloat(a.body.dataset[key]) - parseFloat(b.body.dataset[key])) || byName(a, b));
    table.append(...entries.map(entry => entry.body));
  }
  search.value = params.get('model') || '';
  form.addEventListener('submit', event => event.preventDefault());
  form.addEventListener('input', apply);
  sort.addEventListener('change', order);
  form.querySelector('.mc-status button').addEventListener('click', () => {
    form.reset();
    order();
    apply();
    search.focus();
  });
  form.hidden = false;
  apply();
})();
