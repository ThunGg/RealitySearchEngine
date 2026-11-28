import { SearchController } from './search.js';
import { AdminController } from './admin.js';

class RseClient {
  constructor() {
    this.search = new SearchController();
    this.admin = new AdminController();
  }
}
new RseClient();
